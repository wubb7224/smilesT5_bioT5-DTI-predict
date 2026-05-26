import torch
import pandas as pd
from transformers import T5Tokenizer, T5ForConditionalGeneration
from torch.utils.data import DataLoader, TensorDataset
import os
from tqdm import tqdm
import torch.nn as nn
import time


def load_model(device, model_path):
    print(f"[{time.ctime()}] Start loading Tokenizer")
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    print(f"[{time.ctime()}] Tokenizer loaded successfully")

    print(f"[{time.ctime()}] Start loading T5ForConditionalGeneration")
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device)
    print(f"[{time.ctime()}] T5ForConditionalGeneration loaded successfully")

    model.eval()  # Set to evaluation mode
    return model, tokenizer


def add_space_to_sequence(sequence):
    return " ".join(sequence)


def extract_features_from_sequence(sequences, model, tokenizer, device, batch_size=8):
    print(f"[{time.ctime()}] Start extracting features from sequences")

    # Tokenize sequences
    inputs = tokenizer(sequences, padding=True, truncation=True, return_tensors="pt", max_length=512)
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    print(f"[{time.ctime()}] Tokenizer encoding completed, starting DataLoader preparation")
    dataset = TensorDataset(input_ids, attention_mask)
    data_loader = DataLoader(dataset, batch_size=batch_size)

    all_embeddings = []
    print(f"[{time.ctime()}] Start batch inference")
    for batch in tqdm(data_loader, desc="Processing batches", unit="batch"):
        batch_input_ids, batch_attention_mask = batch
        with torch.no_grad():
            # T5 model outputs the logits of the decoder, we use the last hidden state of the encoder
            outputs = model.encoder(input_ids=batch_input_ids, attention_mask=batch_attention_mask)

        # Extract encoder outputs (last hidden state)
        embeddings = outputs.last_hidden_state[:, 0, :]  # Get the embedding of the first token (CLS token)
        all_embeddings.append(embeddings)

    all_embeddings = torch.cat(all_embeddings, dim=0)
    print(f"[{time.ctime()}] Feature extraction completed")
    return all_embeddings


def process_csv_and_extract_features(csv_file, model, tokenizer, device, output_file, batch_size=8):
    # Read the CSV file
    df = pd.read_csv(csv_file)

    # Ensure that the target sequence column is available
    if 'Target Sequence' not in df.columns:
        print("Error: 'Target Sequence' column not found in the CSV file.")
        return

    # Extract sequences from the 'Target Sequence' column
    sequences = df['Target Sequence'].apply(add_space_to_sequence).tolist()

    # Extract features
    embeddings = extract_features_from_sequence(sequences, model, tokenizer, device, batch_size)

    # Create a new DataFrame with the embeddings
    embeddings_np = embeddings.cpu().numpy()
    column_names = [f'feature_{i}' for i in range(embeddings_np.shape[1])]
    embeddings_df = pd.DataFrame(embeddings_np, columns=column_names)

    # Combine the original DataFrame with the embeddings
    df_combined = df[['SMILES', 'Label']].copy()  # Preserve the original columns
    df_combined[column_names] = embeddings_df  # Add the features as new columns

    # Save the combined DataFrame to a new CSV file
    df_combined.to_csv(output_file, index=False)
    print(f"[{time.ctime()}] Features extracted and saved to {output_file}")


def main():
    print(f"[{time.ctime()}] Program started running")

    # Define file paths
    csv_file = "test.csv"  # Your CSV file with sequences
    output_file = "test_bioT5+.csv"
    model_path = "./bioT5+"  # Update this with your actual model path

    print("Files in model path:", os.listdir(model_path))
    if os.path.exists(model_path):
        print("File exists and is accessible.")
    else:
        print("File is missing or inaccessible.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the model and tokenizer
    model, tokenizer = load_model(device, model_path)

    # Process CSV and extract features
    process_csv_and_extract_features(csv_file, model, tokenizer, device, output_file, batch_size=4)

    print(f"[{time.ctime()}] Program execution completed")


if __name__ == "__main__":
    main()
