import dspy
import yaml

def load_config(yaml_path="config.yaml"):
    with open(yaml_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def create_signature_class(sig_config):
    """Dynamically creates a DSPy Signature class from YAML configuration."""
    name = sig_config.get("name", "DynamicIntent")
    docstring = sig_config.get("docstring", "Dynamic Intent Classification")
    
    # Start building the class attributes
    attrs = {
        "__doc__": docstring,
    }
    
    # Add input fields
    for inp in sig_config.get("inputs", []):
        field_name = inp["name"]
        field_desc = inp.get("desc", getattr(dspy.InputField, "__doc__", None))
        attrs[field_name] = dspy.InputField(desc=field_desc)
        
    # Add output fields
    for out in sig_config.get("outputs", []):
        field_name = out["name"]
        field_desc = out.get("desc")
        attrs[field_name] = dspy.OutputField(desc=field_desc)
    
    # Add type annotations to support DSPy type casting
    annotations = {}
    for out in sig_config.get("outputs", []):
        field_name = out["name"]
        type_str = out.get("type", "str")
        if type_str == "bool":
            annotations[field_name] = bool
        elif type_str == "float":
            annotations[field_name] = float
        else:
            annotations[field_name] = str
            
    attrs["__annotations__"] = annotations

    # Dynamically create and return the class inheriting from dspy.Signature
    return type(name, (dspy.Signature,), attrs)


class DynamicIntentClassifier(dspy.Module):
    def __init__(self, config_path="config.yaml"):
        super().__init__()
        self.config = load_config(config_path)
        
        self.model_name = self.config.get("model_name", "ollama/gemma3:1b")
        self.predictor_type = self.config.get("predictor_type", "Predict")
        
        # Get the active intent name from config
        self.intent_name = self.config.get("active_intent", "DynamicIntent")
        
        # Look up the specific signature config from the 'signatures' dictionary
        all_signatures = self.config.get("signatures", {})
        sig_config = all_signatures.get(self.intent_name, {})
        
        if not sig_config:
            raise ValueError(f"Signature for active_intent '{self.intent_name}' not found in config.yaml.")
            
        # Ensure the name matches the dictionary key
        sig_config["name"] = self.intent_name
        
        # Dynamically create the signature
        self.signature_class = create_signature_class(sig_config)
        
        # Initialize predictor based on configured type
        if self.predictor_type == "ChainOfThought":
            self.predictor = dspy.ChainOfThought(self.signature_class)
        else:
            self.predictor = dspy.Predict(self.signature_class)

    def forward(self, question):
        prediction = self.predictor(question=question)
        
        # Handle matching logic
        match_val = str(getattr(prediction, 'match', 'False')).lower()
        is_match = match_val in ['true', 'yes', '1', 't', 'y']
        
        if is_match:
            try:
                conf = float(getattr(prediction, 'confidence', 1.0))
            except (ValueError, TypeError):
                conf = 1.0

            return dspy.Prediction(
                intent=self.intent_name,
                confidence=conf,
                reason=getattr(prediction, 'reason', getattr(prediction, 'rationale', "Matched!")),
                details=prediction,
                match=True
            )
            
        return dspy.Prediction(
            intent=None,
            confidence=getattr(prediction, 'confidence', 0.0),
            reason=getattr(prediction, 'reason', getattr(prediction, 'rationale', "No intent matched.")),
            match=False
        )
