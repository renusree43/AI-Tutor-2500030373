import time
import torch

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM
)


# =====================================================
# DEVICE CONFIGURATION
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================================
# 1. BERT - ENCODER MODEL
# =====================================================

BERT_MODEL_NAME = "bert-base-uncased"

bert_tokenizer = AutoTokenizer.from_pretrained(
    BERT_MODEL_NAME
)

bert_model = AutoModel.from_pretrained(
    BERT_MODEL_NAME
).to(DEVICE)

bert_model.eval()


def encode_text(text: str):

    if not text.strip():
        raise ValueError("Input text cannot be empty")

    start_time = time.time()

    inputs = bert_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = bert_model(**inputs)

    embeddings = outputs.last_hidden_state

    inference_latency = round(
        (time.time() - start_time) * 1000,
        2
    )

    return {
        "success": True,
        "original_text": text,
        "tokens": bert_tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][0].tolist()
        ),
        "token_count": inputs["input_ids"].shape[1],
        "embedding_dimension": embeddings.shape[-1],
        "embedding_shape": list(embeddings.shape),
        "inference_latency_ms": inference_latency
    }


# =====================================================
# 2. GPT-2 - DECODER MODEL
# =====================================================

GPT2_MODEL_NAME = "gpt2"

gpt2_tokenizer = AutoTokenizer.from_pretrained(
    GPT2_MODEL_NAME
)

gpt2_model = AutoModelForCausalLM.from_pretrained(
    GPT2_MODEL_NAME
).to(DEVICE)

gpt2_model.eval()

# GPT-2 does not have a separate padding token by default.
gpt2_tokenizer.pad_token = gpt2_tokenizer.eos_token


def generate_text(
    text: str,
    max_new_tokens: int = 50,
    do_sample: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9
):

    if not text.strip():
        raise ValueError("Input text cannot be empty")

    if max_new_tokens < 1 or max_new_tokens > 200:
        raise ValueError("max_new_tokens must be between 1 and 200")

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero")

    if not 0 < top_p <= 1:
        raise ValueError("top_p must be between 0 and 1")

    start_time = time.time()

    inputs = gpt2_tokenizer(
        text,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = gpt2_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=gpt2_tokenizer.eos_token_id
        )

    generated_text = gpt2_tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    generated_token_count = (
        outputs.shape[1] - inputs["input_ids"].shape[1]
    )

    inference_latency = round(
        (time.time() - start_time) * 1000,
        2
    )

    return {
        "success": True,
        "original_text": text,
        "generated_text": generated_text,
        "generated_token_count": generated_token_count,
        "generation_method": (
            "sampling" if do_sample else "greedy"
        ),
        "inference_latency_ms": inference_latency
    }


# =====================================================
# 3. mT5 - ENCODER-DECODER TRANSLATION MODEL
# =====================================================

TRANSLATION_MODEL_NAME = "Gunal13/mt5-small-11lang"

translation_tokenizer = AutoTokenizer.from_pretrained(
    TRANSLATION_MODEL_NAME
)

translation_model = AutoModelForSeq2SeqLM.from_pretrained(
    TRANSLATION_MODEL_NAME
).to(DEVICE)

translation_model.eval()


def translate_text(
    text: str,
    direction: str,
    max_new_tokens: int = 100
):

    if not text.strip():
        raise ValueError("Input text cannot be empty")

    if direction == "te_to_en":
        input_text = f"translate Telugu to English: {text}"

    elif direction == "en_to_te":
        input_text = f"translate English to Telugu: {text}"

    else:
        raise ValueError("Unsupported translation direction")

    start_time = time.time()

    inputs = translation_tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = translation_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            early_stopping=True
        )

    translated_text = translation_tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    inference_latency = round(
        (time.time() - start_time) * 1000,
        2
    )

    return {
        "success": True,
        "original_text": text,
        "direction": direction,
        "translated_text": translated_text,
        "inference_latency_ms": inference_latency
    }


# =====================================================
# 4. GPT-2 - AUTOREGRESSIVE GENERATION
#    WITH CAUSAL MASKING DEMONSTRATION
# =====================================================

def demonstrate_autoregressive_generation(
    text: str,
    max_new_tokens: int = 5
):

    if not text.strip():
        raise ValueError("Input text cannot be empty")

    if max_new_tokens < 1 or max_new_tokens > 100:
        raise ValueError("max_new_tokens must be between 1 and 100")

    start_time = time.time()

    inputs = gpt2_tokenizer(
        text,
        return_tensors="pt"
    )

    input_ids = inputs["input_ids"].to(DEVICE)

    sequence_length = input_ids.shape[1]

    # Conceptual attention mask without causal restriction
    unrestricted_mask = torch.ones(
        (sequence_length, sequence_length),
        dtype=torch.int64
    )

    # Lower triangular causal attention mask
    causal_mask = torch.tril(
        unrestricted_mask
    )

    generated_ids = input_ids.clone()

    generation_steps = []

    for step in range(max_new_tokens):

        attention_mask = torch.ones_like(
            generated_ids
        )

        with torch.no_grad():
            outputs = gpt2_model(
                input_ids=generated_ids,
                attention_mask=attention_mask
            )

        # Select logits of the final token
        next_token_logits = outputs.logits[:, -1, :]

        # Convert logits into probabilities
        probabilities = torch.softmax(
            next_token_logits,
            dim=-1
        )

        # Greedy decoding: select the highest probability token
        next_token_id = torch.argmax(
            probabilities,
            dim=-1,
            keepdim=True
        )

        token_id = next_token_id.item()

        predicted_token = gpt2_tokenizer.decode(
            [token_id]
        )

        token_probability = probabilities[
            0, token_id
        ].item()

        generation_steps.append({
            "step": step + 1,
            "predicted_token": predicted_token,
            "token_id": token_id,
            "probability": round(
                token_probability, 6
            )
        })

        generated_ids = torch.cat(
            [generated_ids, next_token_id],
            dim=-1
        )

        if token_id == gpt2_tokenizer.eos_token_id:
            break

    generated_text = gpt2_tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    inference_latency = round(
        (time.time() - start_time) * 1000,
        2
    )

    return {
        "success": True,
        "original_text": text,
        "causal_masking_demonstration": {
            "sequence_length": sequence_length,
            "without_causal_masking": {
                "mask": unrestricted_mask.tolist()
            },
            "with_causal_masking": {
                "mask": causal_mask.tolist()
            }
        },
        "generation_method": "greedy",
        "generation_steps": generation_steps,
        "generated_text": generated_text,
        "generated_token_count": len(generation_steps),
        "inference_latency_ms": inference_latency
    }