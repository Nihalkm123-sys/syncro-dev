# Syncro Intent Test

Syncro Intent Test is an intent classification tool powered by [DSPy](https://github.com/stanfordnlp/dspy) to categorize IT support tickets and user queries dynamically.

## Overview
This application reads a list of helpdesk tickets or queries from a CSV file, processes them using a Large Language Model (local Ollama or via Gemini API), and determines if they match a highly specific intent dynamically defined in a YAML configuration.

## Features
- **Dynamic Intent Signatures**: Easily define and select the active intent to classify (e.g., `DiskCleanupIntent`, `PrintSpoolerIntent`) directly from `config.yaml` without changing the code.
- **DSPy Integration**: Uses `dspy.Predict` or `dspy.ChainOfThought` for structured outputs (match boolean, confidence score, and reasoning).
- **Batch Processing**: Processes tickets iteratively from a CSV file and output results sequentially.
- **Detailed Logging**: Console output tables and log files for tracking progress and reasoning for each dataset item.

## Project Structure
- `main.py`: The entry point script that configures DSPy, parses the input CSV, runs the classifier, and exports results.
- `classifier.py`: Contains `DynamicIntentClassifier` and factory methods to dynamically construct the DSPy Module and Signature from the YAML configuration.
- `config.yaml`: Centralized configuration defining the model, active intent, DSPy signatures, input/output paths, and logging.
- `utils.py`: Contains utility wrappers (e.g., `LoggerWrapper`).

## Configuration (`config.yaml`)
Key parameters:
- `model_name`: Model to use (e.g., `gemini/gemini-2.5-flash` or `ollama/gemma3:1b`). For Gemini, ensure `GEMINI_API_KEY` is set in your environment (e.g., via `.env`).
- `predictor_type`: DSPy predictor to use; options are `Predict` or `ChainOfThought`.
- `active_intent`: The name of the signature to evaluate against the dataset (must match a key in `signatures`).
- `input_csv` & `output_csv`: Paths for the dataset input and classification output.

## Usage
1. Install dependencies listed in `requirements.txt`.
```bash
pip install -r requirements.txt
```
2. (Optional) Set up your API key in a `.env` file if using external models like Gemini:
```env
GEMINI_API_KEY=your_api_key_here
```
3. Run the primary script:
```bash
python main.py
```

The script will read from `input_csv`, execute the classifier for the `active_intent`, and stream results to `output_csv` while displaying a tabular summary in the console.
