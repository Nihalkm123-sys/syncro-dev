import dspy
import os
import sys
import csv
from dotenv import load_dotenv
from classifier import DynamicIntentClassifier
from utils import LoggerWrapper
from datetime import datetime

# Load environment variables (if any needed for gemini etc)
load_dotenv()

def main():
    # Resolve config.yaml path relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "config.yaml")

    # 1) Initialize the dynamic classifier (which loads the config)
    try:
        classifier = DynamicIntentClassifier(config_path=config_path)
    except Exception as e:
        print(f"Failed to load config or initialize classifier: {e}")
        sys.exit(1)

    # Setup Logging if enabled in config
    enable_logging = classifier.config.get("enable_logging", False)
    if enable_logging:
        log_file = classifier.config.get("log_file", "syncro_intent.log")
        # Resolve log file relative to script
        log_path = os.path.join(script_dir, log_file)
        logger = LoggerWrapper(filename=log_path)
        sys.stdout = logger
        sys.stderr = logger

    print(f"--- Starting Syncro Intent Test ---")
    print(f"Start Time: {datetime.now()}")
    print(f"-----------------------------------\n")

    model_name = classifier.model_name
    print(f"Model: {model_name}")
    print(f"Predictor Type: {classifier.predictor_type}")
    print(f"Configured Intent: {classifier.intent_name}")
    print(f"Logging: {'Enabled' if enable_logging else 'Disabled'}")
    
    # 2) Configure DSPy
    try:
        if "gemini" in model_name.lower():
            api_key = os.getenv("GEMINI_API_KEY", "")
            lm = dspy.LM(model_name, api_key=api_key, max_tokens=1000)
        else:
            lm = dspy.LM(model_name, max_tokens=1000)
        dspy.configure(lm=lm)
        print(f"DSPy configured successfully.")
    except Exception as e:
        print(f"Error configuring DSPy: {e}")
        sys.exit(1)
        
    # 3) Process CSV and Output Results Iteratively
    input_csv_rel = classifier.config.get("input_csv", "queries.csv")
    output_csv_rel = classifier.config.get("output_csv", "output/result.csv")
    
    input_csv = os.path.join(script_dir, input_csv_rel)
    output_csv = os.path.join(script_dir, output_csv_rel)
    
    if not os.path.exists(input_csv):
        print(f"Error: Provided input CSV {input_csv} not found.")
        sys.exit(1)
        
    output_dir = os.path.dirname(output_csv)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"\n--- Loading and Processing CSV ---")
    results = []
    fieldnames = []
    
    # Count total rows for progress tracking
    total_rows = 0
    with open(input_csv, mode='r', encoding='utf-8') as f:
        total_rows = sum(1 for line in f) - 1 # Subtract 1 for header

    with open(input_csv, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if 'match' not in fieldnames:
            fieldnames.append('match')
        if 'confidence' not in fieldnames:
            fieldnames.append('confidence')
        if 'reason' not in fieldnames:
            fieldnames.append('reason')

        for i, row in enumerate(reader, 1):
            ticket_id = row.get("ticket_id", "")
            # Assume initial_message contains the query as per user spec
            query_text = row.get("initial_message", "")
            
            print(f"\n[{i}/{total_rows}] Processing Ticket ID: {ticket_id}")
            print(f"Query: {query_text}")
            
            result = classifier(question=query_text)
            
            conf = float(getattr(result, 'confidence', 0.0))
            is_match = 1 if (result.intent and conf > 0.8) else 0
            
            row['match'] = is_match
            row['confidence'] = conf 
            row['reason'] = getattr(result, 'reason', "")
            results.append(row)
            
            if is_match == 1:
                print(f"✅ Intent detected: {result.intent}")
                print(f"Confidence: {conf}")
                print(f"Reasoning: {row['reason']}")
            else:
                print(f"❌ No intent detected.")
                print(f"Reasoning: {row['reason']}")
            
            # Immediately stream output sequentially to file
            file_mode = 'w' if i == 1 else 'a'
            with open(output_csv, mode=file_mode, encoding='utf-8', newline='') as out_f:
                writer = csv.DictWriter(out_f, fieldnames=fieldnames)
                if i == 1:
                    writer.writeheader()
                writer.writerow(row)
                
    print(f"\nResults successfully exported to {output_csv}")

    # 4) Log Tabular Results Summary
    print("\n" + "="*80)
    print(f"{'INDEX':<6} | {'TICKET ID':<12} | {'MESSAGE':<40} | {'MATCH':<6} | {'CONF':<5} | {'REASON':<40}")
    print("-" * 80)
    for index, r in enumerate(results, 1):
        tid = str(r.get('ticket_id', ''))[:10]
        msg_full = r.get('initial_message', '')
        msg = (msg_full[:37] + '...') if len(msg_full) > 37 else msg_full
        
        match = "YES" if str(r.get('match')) == '1' else "NO"
        reason_full = r.get('reason', '')
        reason = (reason_full[:37] + '...') if len(reason_full) > 37 else reason_full
        
        try:
            conf_val = float(r.get('confidence', 0.0))
            conf = f"{conf_val:.2f}"
        except ValueError:
            conf = "0.00"

        # print(f"{index:<6} | {tid:<12} | {msg:<40} | {match:<6} | {conf:<5} | {reason:<40}")
        print(f"{index:<6} | {tid:<12} | {msg:<40} | {match:<6} | {conf:<5} | {reason_full}")
    print("="*80 + "\n")

    print(f"End Time: {datetime.now()}")

if __name__ == "__main__":
    main()
