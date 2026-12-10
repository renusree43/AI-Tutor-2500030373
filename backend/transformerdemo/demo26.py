# Softmax and Next-Token Probability Calculation
# Convert logits into probabilities using Softmax and identify the top five next-token candidates.
 
 
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
 
# Load pretrained GPT-2 tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
 
# Load pretrained GPT-2 language model
model = GPT2LMHeadModel.from_pretrained("gpt2")
 
# Set evaluation mode
model.eval()
 
# Accept input from the user
text = input("Enter a sentence: ") or "What is artificial intelligence?"
 
# Tokenize input
inputs = tokenizer(text, return_tensors="pt")
input_ids = inputs["input_ids"]
 
# Extract tokens
tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
 
print("\nTokens:", tokens)
print("Token IDs:", input_ids.tolist())
 
# Perform inference
with torch.no_grad():
    outputs = model(**inputs)
 
# Extract logits from final input position
logits = outputs.logits[0, -1, :]
 
# Convert logits into probabilities
probabilities = torch.softmax(logits, dim=-1)
 
# Select top 5 probabilities(top k approach)
top_probabilities, top_token_ids = torch.topk(probabilities, 5)
 
# Display top 5 predictions()
print("\nTop 5 Next-Token Predictions:")
 
for token_id, probability in zip(top_token_ids, top_probabilities):
 
    # Convert token ID into readable text
    predicted_token = tokenizer.decode([token_id.item()])
 
    # Display token and probability
    print(predicted_token, ":", probability.item())
 
# Display sum of probabilities
print("\nSum of Probabilities:", probabilities.sum().item())