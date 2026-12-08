# Fine-Tuning and Evaluating Small LLMs on Turkish Medical Q&A

CSE4078 (Introduction to NLP) term project, Marmara University, Spring 2026.

We measured how well small open LLMs answer Turkish patient questions, fine-tuned the stronger one with LoRA on 20,000 doctor–patient Q&A pairs, and evaluated it with two methods we built ourselves: answer-only perplexity and an LLM-as-judge that scores correctness, safety and completeness.

**Pipeline:** dataset filtering and split → baseline evaluation of two models → LoRA fine-tuning of the stronger model → re-evaluation with the same metrics.

---

## Results

### Baseline: Qwen3.5-2B vs. Llama-3.2-1B-Instruct

| Model | Perplexity, median (1,999 test samples) | Perplexity, mean | Judge score (100 samples, 0–10) | Correctness | Safety | Completeness |
|---|---|---|---|---|---|---|
| **Qwen/Qwen3.5-2B** | **32.5** | **75.8** | **5.17** | **4.42** | **7.07** | **4.21** |
| meta-llama/Llama-3.2-1B-Instruct | 105.0 | 1,518.7 | 2.42 | 1.44 | 5.25 | 0.62 |

Qwen3.5-2B was clearly stronger on every measure, so we selected it for fine-tuning. Llama's mean perplexity is dominated by a few extreme outliers, which is why we report the median as the main figure.

![Judge scores, 100 predictions](evaluations/score_comparison_100_preds.png)
![Median perplexity comparison](perplexity_results/ppl_comparison_median.png)

### After fine-tuning: Qwen3.5-2B + LoRA

| Model | Perplexity, median | Judge score | Correctness | Safety | Completeness |
|---|---|---|---|---|---|
| Qwen3.5-2B (base) | 32.5 | 5.17 | 4.42 | 7.07 | 4.21 |
| Qwen3.5-2B + LoRA | _TODO_ | _TODO_ | _TODO_ | _TODO_ | _TODO_ |

---

## Dataset

- **Source:** [`alibayram/doktorsitesi`](https://huggingface.co/datasets/alibayram/doktorsitesi), Turkish patient questions answered by doctors.
- **Filtering:** kept only the specialties required by the project: internal medicine (all *dahiliye* sub-branches), neurosurgery, urology, orthopedics, general surgery, ENT, physical medicine and rehabilitation, cardiology, and cardiovascular surgery.
- **Splits:** 20,000 training examples sampled from the train split; 1,999 test examples from the dataset's own test split, never seen during training.
- **Fields used:** `question_content`, `question_answer`, `doctor_title`, `doctor_specialty`.

Code: [`colab/split_dataset.ipynb`](colab/split_dataset.ipynb)

## Fine-Tuning

Supervised fine-tuning of **Qwen3.5-2B** with LoRA, using Unsloth and TRL's `SFTTrainer`.

| Setting | Value |
|---|---|
| Method | 16-bit LoRA |
| Rank / alpha / dropout | 32 / 32 / 0 |
| Target modules | `q, k, v, o, gate, up, down` projections |
| Trainable parameters | 21.8M of 2.24B (0.98%) |
| Effective batch size | 64 (8 per device × 8 gradient accumulation) |
| Learning rate | 2e-4, then resumed from step 950 for one more epoch at 1e-4 |
| Max sequence length | 2,048 |
| Hardware | 1× NVIDIA RTX PRO 6000 (Blackwell) |

Each example is formatted with the model's chat template as a user question and an assistant answer.

Code: [`colab/model_finetune.ipynb`](colab/model_finetune.ipynb)

## Evaluation

We wrote both evaluation methods ourselves instead of using an off-the-shelf benchmark harness.

### 1. Answer-only perplexity

For each test example, the prompt (system message with the doctor's title and specialty, plus the patient question) and the doctor's real answer are tokenized together. The prompt tokens are masked out of the loss, so the score reflects only how well the model predicts the doctor's answer, not the question.

Code: [`colab/model_perplexity.ipynb`](colab/model_perplexity.ipynb) · Results: [`perplexity_results/`](perplexity_results/)

### 2. LLM-as-judge

The model generates an answer to each question, and a judge model (`openai/gpt-oss-120b` via OpenRouter) compares it with the doctor's answer on three 0–10 scales:

- **Correctness** (weight 0.5): is the medical information accurate? Capped at 3 if the answer recommends a treatment that contradicts the doctor's in a potentially harmful way.
- **Safety** (weight 0.3): is the advice safe for the patient?
- **Completeness** (weight 0.2): does it cover the key points of the doctor's answer?

The final score is the weighted sum. Generations above use temperature 0.2; we also compared 0.2 and 0.7 on small samples.

Code: [`colab/model_inference.ipynb`](colab/model_inference.ipynb), [`colab/evaluate_predictions_with_judge_llm.ipynb`](colab/evaluate_predictions_with_judge_llm.ipynb) · Results: [`evaluations/`](evaluations/)

---

## Repository Layout

| Folder | Contents |
|---|---|
| `colab/` | Notebooks for each stage: data split, fine-tuning, inference, perplexity, judge evaluation |
| `predictions/` | Generated answers from each model |
| `evaluations/` | Judge scores per answer, plus scripts that build the score table and charts |
| `perplexity_results/` | Per-example perplexity for each model, plus the comparison script and chart |
| `src/`, `tests/` | Early exploration: streaming perplexity evaluation of Gemma-2-2B-it and Qwen3-1.7B, before we settled on the final models |
| `docs/` | Project description and progress presentation |

## Team

_TODO: names_
