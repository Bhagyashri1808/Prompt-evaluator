# Developer Guide — Travel Ad Image Prompt Evaluator

**Author:** Senior Engineer handoff document  
**Notebooks:** `001_prompting.ipynb`, `001_prompting_only.ipynb`  
**Purpose:** Understand what was built, why each part exists, and how to adapt it for new use cases.

---

## What Was Built

An automated pipeline that:
1. **Generates test cases** for a prompt using Claude
2. **Runs the prompt** against each test case
3. **Grades the output** using Claude (text or vision)
4. **Produces a scored HTML report** with output, reasoning, and pass rate

Originally built for text output evaluation, then extended to support **image generation and visual grading** for travel advertisement images using FLUX (via HuggingFace) and Pillow for text compositing.

---

## Notebook Relationship

| Notebook | Purpose |
|---|---|
| `001_prompting.ipynb` | Full pipeline — generates images via HuggingFace, composites text banner with Pillow, grades images using Claude vision |
| `001_prompting_only.ipynb` | Prompt-only evaluation — skips image generation entirely, evaluates the FLUX prompt text itself. Use this to iterate on prompts cheaply before generating images. |

**Start with `001_prompting_only.ipynb`** when iterating on the prompt template. Switch to `001_prompting.ipynb` when you want to validate actual image output.

---

## Architecture Overview

```
Cell 5: generate_dataset()
    └─ Generates N test cases (prompt_inputs + solution_criteria) using Claude
    └─ Saves to dataset.json

Cell 6: run_prompt(prompt_inputs)
    └─ Your prompt logic lives here — THIS IS WHAT YOU ARE EVALUATING
    └─ Returns: { flux_prompt, file_path, image_base64 }

Cell 7: run_evaluation()
    └─ Loops over dataset.json
    └─ Calls run_prompt() for each test case
    └─ Calls grade_output() to score the result
    └─ Writes output.json + output.html
```

---

## Cell-by-Cell Reference

### Cell 0 — Imports
Standard library imports. Notable additions beyond basics:
- `PIL (Image, ImageDraw, ImageFont)` — for compositing text onto images
- `requests` — for HuggingFace API calls
- `base64`, `io`, `uuid` — for image encoding and file naming

---

### Cell 1 — Client Init + Helper Functions

**Key variables to configure:**
```python
model = "claude-sonnet-4-6"      # Claude model used for ALL LLM calls
HF_API_KEY = os.getenv("HF_API_KEY")   # HuggingFace API key from .env
HF_MODEL = "black-forest-labs/FLUX.1-schnell"  # Image generation model
OUTPUT_IMAGES_DIR = "output_images"    # Where generated images are saved
```

**Key functions:**

`chat(messages, system, temperature, stop_sequences)`
- Central LLM call used everywhere in the evaluator
- Changing `model` here affects dataset generation AND grading

`generate_hf_image(prompt, max_retries=3, max_side=768)`
- Calls HuggingFace FLUX API
- Saves full-res PNG to `output_images/`
- Returns resized JPEG base64 (768px max) for Claude vision — keeps token count within limits
- Has retry logic: if model is loading, waits 30s and retries up to 3 times
- **To switch image model:** change `HF_MODEL`

`composite_advertisement(image_bytes, prompt_inputs)`
- Takes raw image bytes + tour details dict
- Draws a dark semi-transparent banner at the bottom of the image
- Renders: destination (large white), duration + price (yellow), highlights as bullets (light blue)
- Uses `Arial Unicode.ttf` — supports ₹ symbol
- **Font path is macOS-specific:** `/System/Library/Fonts/Supplemental/Arial Unicode.ttf`. Change this for Linux/Windows deployments.
- Returns `(file_path, image_base64)` — file_path is full-res on disk, base64 is resized for Claude

---

### Cell 2 — Report Builder

`generate_prompt_evaluation_report(evaluation_results)`
- Generates a self-contained HTML file
- Reads these keys from each result: `image_base64`, `file_path`, `flux_prompt`, `score`, `reasoning`, `test_case`
- Output column shows: embedded image → file path → flux prompt
- Score colour coding: green ≥8, yellow 6-7, red ≤5

**To change the pass threshold:** find `s >= 7` in the pass rate calculation and update it.

---

### Cell 3 — PromptEvaluator Class

This is the engine. Understanding these four methods is essential.

---

#### `generate_dataset(task_description, prompt_inputs_spec, num_cases, output_file)`

Generates synthetic test cases using Claude.

| Parameter | What it does |
|---|---|
| `task_description` | Tells Claude what your prompt is trying to accomplish. **Most important input for dataset quality.** |
| `prompt_inputs_spec` | Dict of `{key: description}` — defines what inputs your prompt accepts. Claude generates realistic values for each. |
| `num_cases` | How many test cases to generate. Keep at 1-3 to avoid rate limits. |
| `output_file` | Where to save the dataset JSON. |

**Each generated test case contains:**
```json
{
  "prompt_inputs": { "Destination": "...", "Highlights": "..." },
  "solution_criteria": ["criterion 1", "criterion 2"],
  "task_description": "...",
  "scenario": "..."
}
```

**`solution_criteria` directly affects the score.** Claude generates these automatically from `task_description`. If scores feel too harsh or too lenient, the criteria are the reason — adjust `task_description` to be more or less specific.

---

#### `grade_output(test_case, image_base64, flux_prompt, extra_criteria)`

Scores the output on a 1-10 scale.

**Two modes:**
- `image_base64 = None` → grades the **flux prompt text** (used in `001_prompting_only.ipynb`)
- `image_base64 = <data>` → grades the **actual image** using Claude vision (used in `001_prompting.ipynb`)

**Scoring bands (hardcoded in the grading prompt):**

| Score | Meaning |
|---|---|
| 1–3 | Violates a mandatory requirement |
| 4–6 | Meets mandatory but has significant secondary gaps |
| 7–8 | Meets all mandatory + most secondary, minor issues |
| 9–10 | Meets everything |

**What controls the score:**
1. `solution_criteria` from the test case — auto-generated, changes per test
2. `extra_criteria` passed to `run_evaluation()` — fixed, applies to every test case
3. The grading prompt itself (inside `grade_output`) — the scoring guidelines and instructions

**To make scoring stricter:** add more constraints to `extra_criteria`.  
**To make scoring more lenient:** reduce criteria in `task_description` or loosen `extra_criteria`.

---

#### `run_test_case(test_case, run_prompt_function, extra_criteria)`

Calls `run_prompt_function` with the test case inputs, then calls `grade_output`.
- If `run_prompt` returns `image_base64=None` → text grading mode
- If `run_prompt` returns actual base64 → vision grading mode

---

#### `run_evaluation(run_prompt_function, dataset_file, extra_criteria, json_output_file, html_output_file)`

Orchestrates the full evaluation loop.

- Strips `image_base64` before writing `output.json` to keep file size small
- Keeps `image_base64` in memory for the HTML report
- Runs test cases concurrently using `ThreadPoolExecutor`

---

### Cell 5 — Dataset Generation (configure here)

```python
dataset = evaluator.generate_dataset(
    task_description="...",     # What your prompt does — drives test case quality
    prompt_inputs_spec={...},   # Input fields your prompt accepts
    num_cases=1,                # Keep low to avoid rate limits
    output_file="dataset.json",
)
```

**Re-run this cell only when you want fresh test cases.** The dataset persists in `dataset.json` — you can re-run cells 6-7 without regenerating it.

---

### Cell 6 — run_prompt (your prompt lives here)

**This is the only cell you edit when testing a new prompt.**

In `001_prompting_only.ipynb`, the current implementation is:

```python
def build_flux_prompt(prompt_inputs, collage=False):
    # Fixed template with {destination} and {highlights} slots
    # collage=False → single wide scene
    # collage=True  → hero + 2 small panels layout
```

```python
def run_prompt(prompt_inputs, collage=False):
    flux_prompt = build_flux_prompt(prompt_inputs, collage=collage)
    return {
        "flux_prompt": flux_prompt,
        "file_path": None,       # None = skip image generation
        "image_base64": None,    # None = grade prompt text only
    }
```

**To re-enable image generation:** replace `None` values with actual FLUX output:
```python
file_path, image_base64 = generate_hf_image(flux_prompt)
raw_bytes = base64.b64decode(image_base64)
file_path, image_base64 = composite_advertisement(raw_bytes, prompt_inputs)
```

---

### Cell 7 — Run Evaluation (configure extra_criteria here)

```python
results = evaluator.run_evaluation(
    run_prompt_function=run_prompt,
    dataset_file="dataset.json",
    extra_criteria=(
        "..."   # Mandatory requirements applied to every test case
    ),
)
```

`extra_criteria` are treated as **mandatory** — any violation scores 3 or lower. Keep these as the non-negotiable minimum bar, not aspirational goals.

---

### Cell 8 — Quick Image Generator (`001_prompting_only.ipynb` only)

```python
MY_PROMPT = """paste any FLUX prompt here"""
file_path, _ = generate_hf_image(MY_PROMPT.strip())
print(f"Image saved to: {file_path}")
```

Run this cell independently to test any prompt against FLUX without going through the full evaluation loop.

---

## How Scores Are Affected — Summary

```
score = f(solution_criteria, extra_criteria, grading_prompt)

solution_criteria  ← controlled by task_description (Cell 5)
extra_criteria     ← controlled by you in Cell 7
grading_prompt     ← inside grade_output() in Cell 3
```

| If scores are too low | Check |
|---|---|
| Consistently 1–3 | `extra_criteria` too strict, or `run_prompt` output not meeting basics |
| Consistently 4–6 | `solution_criteria` has secondary requirements `run_prompt` can't meet |
| Stuck at 7 | Specific secondary criteria gap — read the `reasoning` field in the report |
| Inconsistent | Dataset too varied — reduce `num_cases` or narrow `task_description` |

---

## Adapting This Evaluator for a New Use Case

This evaluator is generic. Here's the minimum change set to repurpose it:

### Step 1 — Cell 5: Describe the new task
```python
task_description = "Your new task description here"
prompt_inputs_spec = {
    "InputKey1": "Description of input 1",
    "InputKey2": "Description of input 2",
}
```

### Step 2 — Cell 6: Replace run_prompt
Write a new `run_prompt(prompt_inputs)` that:
- Takes the `prompt_inputs` dict
- Runs your prompt/logic
- Returns `{"flux_prompt": <output_text>, "file_path": None, "image_base64": None}`
- If grading text: return the text output as `flux_prompt`, leave others as `None`
- If grading an image: populate `image_base64` with a base64 JPEG ≤768px

### Step 3 — Cell 7: Update extra_criteria
Replace with mandatory requirements for your new task.

### Step 4 — Cell 3 grade_output (optional)
The grading prompt inside `grade_output` currently references "travel advertisement". For a very different domain, update the framing text inside the eval templates to match your use case. The scoring bands (1-10) and JSON output format do not need to change.

---

## Environment Setup

**`.env` file required:**
```
ANTHROPIC_API_KEY="sk-ant-..."
HF_API_KEY="hf_..."
```

**Python dependencies:**
```
anthropic
python-dotenv
requests
Pillow
```

**Font (macOS):**
`/System/Library/Fonts/Supplemental/Arial Unicode.ttf` — required for ₹ symbol rendering.
On Linux: install `fonts-noto` or point `FONT_PATH` to any Unicode-capable `.ttf`.

---

## Known Limitations

| Limitation | Detail |
|---|---|
| HuggingFace free tier | Monthly credit limit — switch to a paid tier or local Ollama for sustained use |
| FLUX.1-schnell text rendering | Cannot reliably render text in images — always composite text separately with Pillow |
| FLUX multi-destination | Prompts with two destinations (e.g. "Bangkok & Hanoi") produce blended or geographically inaccurate scenes — template now extracts primary destination only |
| Assistant prefill | `claude-sonnet-4-6` does not support assistant message prefill — JSON is extracted via regex instead |
| Font path | Hardcoded to macOS path — update `FONT_PATH` in `composite_advertisement` for other OS |
| Collage reliability | FLUX attempts hero+small panel layout but panel separation is not guaranteed — results are "inspired by" collage, not pixel-perfect |
