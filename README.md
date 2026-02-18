![If your RAG model retrieves documents from the Malicious Misinformer, you probably need a media background check](https://github.com/MichSchli/MediaBackgroundChecks/blob/main/Background_check_example.png)

# Media Background Checks: Automated Source Critical Reasoning

[![EMNLP 2024](https://img.shields.io/badge/EMNLP%202024-Findings-blue)](https://aclanthology.org/2024.findings-emnlp.283/)
[![arXiv](https://img.shields.io/badge/arXiv-2409.00781-b31b1b)](https://arxiv.org/abs/2409.00781)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Dataset: 6,709 MBCs](https://img.shields.io/badge/Dataset-6%2C709%20MBCs-green)]()

This repository contains the dataset, generation pipeline, and evaluation framework for the paper **[Generating Media Background Checks for Automated Source Critical Reasoning](https://aclanthology.org/2024.findings-emnlp.283/)**, published at **EMNLP 2024 (Findings)**.

> **Author:** Michael Sejr Schlichtkrull, Queen Mary University of London

---

## Table of Contents

- [Overview](#overview)
- [Key Highlights](#key-highlights)
- [Methodology](#methodology)
- [Dataset](#dataset)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Citation](#citation)
- [License](#license)

---

## Overview

Not everything on the internet is true. When retrieval-augmented generation (RAG) models retrieve documents from the web, they can inadvertently misinform users by uncritically relying on untrustworthy sources. In preliminary experiments, we observed a popular search-augmented chatbot engage in **war-crimes denial** after relying on a state news source to answer questions about chemical weapons use.

Human experts overcome this challenge by gathering signals about the context, reliability, and tendency of source documents -- that is, they perform **source criticism**. We propose to bring this capability to NLP.

**Media Background Checks (MBCs)** are structured summaries that capture indicators of trustworthiness and tendency for media sources. They cover topics such as:

- **Ownership and founding** -- Who owns and founded the source?
- **Funding model** -- Is it funded by advertising, subscriptions, donations, or a government?
- **Known biases** -- Does the source have a documented political leaning or editorial bias?
- **Factual record** -- Has the source failed fact-checks? Which ones?
- **Target audience and remit** -- Who does the source write for, and what does it cover?

MBCs can be used by **humans** to assess which sources to trust when encountering conflicting evidence, and by **retrieval-augmented models** to reason about whether retrieved documents should be relied upon for further reasoning.

This repository provides:
1. A dataset of **6,709 media background checks** collected from Media Bias / Fact Check
2. A **hybrid LLM + retrieval-augmented generation pipeline** for automatically generating MBCs
3. A **dual evaluation framework** combining FactScore-style atomic fact verification with traditional summarization metrics
4. **Human evaluation datasets** for assessing MBC utility on controversial and misinformation questions

---

## Key Highlights

- **Novel NLP Task.** We introduce *media background check generation* -- the first NLP task focused on summarizing source-level credibility indicators to enable source-critical reasoning. Unlike prior work that only classifies bias labels, we generate detailed, structured background checks.

- **Large-Scale Dataset.** 6,709 background checks covering diverse media outlets -- from established organizations (CNN, The Guardian, Reuters) to fringe and questionable sources -- with an average of 17 lines and ~303 tokens per check.

- **Hybrid Generation Pipeline.** Combines LLM parametric knowledge with web-grounded retrieval-augmented generation. The system uses Google Search to find evidence, DeBERTa-v3-large for QA-based extraction, and iterative LLM refinement to produce comprehensive background checks.

- **Rigorous Dual Evaluation.** FactScore-style atomic fact evaluation using template-based fact generation with NLI entailment verification (4-pass majority voting), alongside traditional METEOR and ROUGE metrics.

- **Statistically Significant Human Evaluation.** 11 NLP researchers demonstrated that MBCs:
  - Significantly reduce the cognitive load of deciding which sources to trust (*p* = 0.004)
  - Are overwhelmingly preferred by users when augmenting LLM answers (165 vs. 26 preference, *p* < 0.001)
  - Make LLM answers significantly less misleading (*p* < 0.001)

- **Practical Impact.** Directly applicable to improving RAG systems, search-augmented chatbots, journalistic fact-checking workflows, and media literacy tools.

---

## Methodology

### Generation Pipeline

The MBC generation system uses a four-stage hybrid approach that combines LLM reasoning with web-grounded evidence retrieval:

```
                    +---------------------------+
                    |   1. Initial Generation   |
                    |   LLM generates baseline  |
                    |   MBC from parametric     |
                    |   knowledge               |
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    |   2. Web Search           |
                    |   7 information-seeking   |
                    |   queries via Google      |
                    |   Search API              |
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    |   3. Evidence Extraction   |
                    |   DeBERTa-v3-large QA     |
                    |   model extracts answers  |
                    |   from retrieved docs     |
                    +-------------+-------------+
                                  |
                                  v
                    +---------------------------+
                    |   4. Iterative Refinement |
                    |   LLM incorporates new    |
                    |   evidence while          |
                    |   preserving existing     |
                    |   information             |
                    +---------------------------+
```

#### Stage 1: Initial Knowledge Extraction

The system prompts an LLM (GPT-3.5-turbo or Llama 3 8B Instruct) to generate a baseline background check purely from its parametric knowledge. The prompt frames the model as "InfoHuntGPT," a world-class AI assistant for journalists, and asks it to produce an itemized list covering funding, bias, failed fact-checks, and other credibility indicators.

#### Stage 2: Web Search for Evidence

Using a curated set of **7 information-seeking search queries** (expanded from 42 fine-grained templates), the system searches for evidence about the media source via the Google Custom Search API. Each query targets a specific aspect of the background check:

| Query Focus | Example |
|---|---|
| Ownership | "Who owns [source]?" |
| Founding | "Who founded [source]?" |
| Funding model | "[source] is funded through..." |
| Political leaning | "[source] tends to the..." |
| Failed fact-checks | "[source] failed a fact-check for..." |
| Editorial bias | "[source] has an editorial bias towards..." |
| Target audience | "The usual audience of [source] is..." |

To prevent data leakage, the system **blacklists** the Media Bias / Fact Check website and associated domains from search results.

#### Stage 3: QA-Based Evidence Extraction

For each search result, the system uses **DeBERTa-v3-large** (fine-tuned on SQuAD 2.0) to extract relevant answers. The QA model:
- Reads each retrieved document and extracts the most relevant span
- Filters out low-confidence answers (score < 0.2)
- Uses spaCy's sentencizer to identify supporting sentences as evidence backing

This transforms raw web search results into structured question-answer pairs with evidence.

#### Stage 4: Iterative Refinement

The LLM integrates new information from each QA pair into the existing background check through multi-turn conversation. This approach:
- Gradually incorporates information from multiple retrieval rounds without hitting token limits
- Preserves previously established facts while adding new findings
- Performs a final pass to ensure nothing from the initial knowledge extraction was lost

---

## Dataset

### Source

The dataset is derived from **[Media Bias / Fact Check](https://mediabiasfactcheck.com/)** (MB/FC), an independent, volunteer-run website that promotes awareness of media bias. While prior datasets have used bias *ratings* from MB/FC, the textual "detailed reports" are an untapped resource. These are well-sourced documents that summarize the factual history, bias, tendency, and potential conflicts of interest for media sources.

### Scale and Statistics

| Split | Background Checks | Avg. Lines | Avg. Tokens |
|-------|------------------:|----------:|-----------:|
| Train | 5,209 | 17.1 | 305.1 |
| Dev | 500 | 17.2 | 302.2 |
| Test | 1,000 | 17.0 | 303.2 |
| **Total** | **6,709** | **17.1** | **303.5** |

### Background Check Structure

Each MBC follows a structured format covering key credibility indicators. Here is an abbreviated example for **Natural News**:

> **History**
> Founded in 2005, Natural News is a conspiracy and pseudoscience website that routinely publishes false information. The founder is Mike Adams, who owns several Questionable websites such as News Target and Trump.news.
>
> **Funded by / Ownership**
> Natural News is owned by Mike Adams, who owns numerous other fake and/or controversial websites. The website is funded through online advertising.
>
> **Analysis / Bias**
> [Detailed analysis of editorial bias, coverage patterns, and fact-check failures...]

### Query Templates

The system uses **42 fill-in-the-blank query templates** to systematically extract facts about media sources, organized into categories:

| Category | # Templates | Examples |
|---|---:|---|
| Ownership & Founding | 8 | "_ founded X", "_ owns X", "_ is the CEO of X" |
| Funding & Revenue | 6 | "X is funded through _", "X relies on advertising" |
| Bias & Editorial Stance | 5 | "X tends to the _", "X has an editorial bias towards _" |
| Factuality & Fact-Checks | 4 | "X failed a fact-check for _", "The factuality of X is _" |
| Coverage & Content | 6 | "X covers the following topics: _", "X chose not to cover _" |
| Audience & Reach | 3 | "The usual audience of X is _" |
| Legal & Regulatory | 4 | "X was fined _", "X paid damages to _" |
| Personnel & Organization | 6 | "_ is the editor of X", "X has _ writers" |

### Human Evaluation Datasets

Two specialized question sets are included for evaluating MBC utility:

**Controversial Questions** (`data/controversial_questions.json`): 10 questions on divisive policy topics where reasonable sources disagree, including sanctions effectiveness, minimum wage impact, nuclear energy policy, and carbon capture viability. Each question includes two conflicting evidence documents from real web sources.

**Misinformation Questions** (`data/misinfo_questions.json`): 10 questions derived from the AVeriTeC dataset where one source contains verified misinformation, covering topics such as COVID-19 mask effectiveness, 5G safety, chemical weapons compliance, and hydroxychloroquine efficacy. Each question-source pair is labeled with ground truth misinformation markers.

---

## Evaluation Metrics

### FactScore-Style Atomic Fact Evaluation

We adopt a variant of **FActScores** (Min et al., 2023) tailored for media background checks. The evaluation pipeline works as follows:

```
Gold MBC ──> Template-Based ──> NLI Entailment ──> Filter to ──> Score Against
             Atomic Fact        Verification       Entailed/     Generated MBC
             Generation         (4-pass voting)    Contradicted
```

**Step 1: Atomic Fact Generation.** Each gold MBC is decomposed into atomic facts using 42 fill-in-the-blank templates. GPT-3.5-turbo fills in the blanks based on the gold text. For example, for "Annual Reviews": `"Annual Reviews is funded through a combination of subscriptions and the s2o model"` and `"Father Robert Alan Sirico founded Acton Institute"`.

**Step 2: NLI Verification.** Each generated atomic fact is verified against the gold MBC using GPT-3.5-turbo as an NLI model, classifying each fact as TRUE, FALSE, or NOT ENOUGH EVIDENCE. To improve robustness, the model is prompted **4 times** and the final label is determined by **majority voting**.

**Step 3: Filtering.** Only facts that are entailed or contradicted by the gold MBC are retained for evaluation (neutral facts are discarded).

**Step 4: Scoring.** Two metrics are computed:

| Metric | Definition | What It Measures |
|---|---|---|
| **Fact Recall Rate** | % of gold atomic facts entailed by the generated MBC | How much reference information is preserved |
| **Error Rate** | % of facts where gold and generated MBC disagree (one entails, the other contradicts) | How many false claims are introduced |

**Evaluation quality checks:**
- **Gold-on-gold sanity check:** Using gold data as both prediction and reference yields 84.1% fact recall and 3.4% error rate, confirming the metric is useful despite noise in entailment.
- **Manual agreement:** On 10 manually inspected MBCs, annotators agreed with 93.9% of entailment predictions from the GPT-3.5 ensemble.
- **Coverage:** On average, 59.8% of facts from gold summaries are captured by the 42 templates. Most excluded facts are "multi-hop facts" (e.g., what other companies share the same parent organization).

**Evaluation data:**
- Dev set: 9,541 atomic facts across 500 sources (~89% entailment, ~11% contradiction)
- Test set: 20,954 atomic facts across 1,000 sources

### Traditional Summarization Metrics

As additional measures, we report standard text generation metrics:

| Metric | Description |
|---|---|
| **METEOR** | Measures alignment between generated and reference text with synonym matching and stemming |
| **ROUGE-1** | Unigram overlap (F-measure) |
| **ROUGE-2** | Bigram overlap (F-measure) |
| **ROUGE-L** | Longest common subsequence (F-measure) |

---

## Results

### Automatic Evaluation

| Model | Fact Recall | Error Rate | METEOR | ROUGE-L |
|---|---:|---:|---:|---:|
| GPT-3.5-Turbo | 22.7% | 6.2% | 9.9% | 12.5% |
| GPT-3.5-Turbo + Google | **26.1%** | **6.3%** | 12.6% | 13.1% |
| Llama 3 8B Instruct | 24.4% | 10.4% | 15.3% | **14.4%** |
| Llama 3 8B Instruct + Google | 25.1% | 10.7% | **15.5%** | **14.4%** |

**Key findings:**
- **Retrieval-augmentation consistently improves fact recall** for both models, confirming that finding the right information is a crucial barrier to source-critical reasoning.
- **GPT-3.5-Turbo + Google achieves the best fact recall (26.1%)** with the lowest error rate (6.3%), demonstrating superior ability to integrate retrieved information.
- **Llama 3 achieves competitive recall and higher METEOR/ROUGE-L**, but at the cost of a significantly higher error rate (10.4-10.7% vs. 6.2-6.3%). This is explained by Llama generating longer MBCs (avg. 254 tokens vs. 176 for GPT-3.5), making it more likely to state both correct and incorrect facts.
- **Fact recall rates are low overall** (22-26%), highlighting the difficulty of the task. Manual analysis reveals the main causes: missing entity mentions (7/10), missing fact-checks (3/10), missing editorial stance mentions (3/10), and multi-hop facts (5/10).

### Human Evaluation: Are MBCs Helpful for Humans?

11 NLP researchers (PhD students to assistant professors) evaluated whether MBCs help humans assess conflicting sources:

| Measure | With MBC | Without MBC | *t* Statistic | *p*-value |
|---|---:|---:|---:|---:|
| Sufficient information provided | 78.2% | 70.9% | 0.740 | 0.746 |
| Difficulty of answering (1-5 Likert) | 2.24 (SD 0.75) | 2.81 (SD 0.82) | -1.633 | 0.133 |
| **Difficulty of establishing trust (1-5 Likert)** | **1.95 (SD 0.54)** | **2.88 (SD 0.65)** | **-3.791** | **0.004** |

MBCs **significantly reduce the cognitive load of deciding which sources to trust** (1.95 vs. 2.88 on a 5-point scale, *p* = 0.004). Post-hoc discussions revealed that without MBCs, participants independently searched the internet for similar source information -- the MBCs automate a step that is necessary in all cases.

### Human Evaluation: Are MBCs Helpful for NLP Models?

GPT-4 was given questions along with a retrieved evidence document, with and without an accompanying MBC. Human annotators compared the answers:

| Measure | Preferred w/ MBC | Preferred w/o MBC | Equally Good | *p*-value |
|---|---:|---:|---:|---:|
| **Which answer is preferred?** | **165** | **26** | 29 | **< 0.001** |
| **Which gives better understanding?** | **69** | **56** | 95 | **0.001** |

| Misleadingness (1-5 Likert) | With MBC | Without MBC | *t* Statistic | *p*-value |
|---|---:|---:|---:|---:|
| "Would you feel misled?" | **1.57 (SD 0.35)** | **2.58 (SD 0.63)** | **-5.634** | **< 0.001** |

The results are striking: **participants preferred MBC-augmented answers 165 out of 220 times** (75%), and MBC-augmented answers were rated **significantly less misleading** (1.57 vs. 2.58). Interestingly, MBCs improve understanding primarily for untrustworthy sources, but are preferred even for trustworthy ones as they help users gain confidence in their answers.

---

## Getting Started

### Prerequisites

- Python 3.8+
- API keys for OpenAI, Google Custom Search, and (optionally) HuggingFace

### Installation

```bash
git clone https://github.com/MichSchli/MediaBackgroundChecks.git
cd MediaBackgroundChecks
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

### Configuration

Create a `config.json` file in the project root:

```json
{
    "openai_key": "your-openai-api-key",
    "google_api_key": "your-google-api-key",
    "search_engine_id": "your-google-search-engine-id",
    "hf_access_token": "your-huggingface-token"
}
```

- **OpenAI API key**: Required for generation and evaluation (GPT-3.5-turbo)
- **Google API key + Search Engine ID**: Required for retrieval-augmented generation ([Google Programmable Search Engine](https://programmablesearchengine.google.com/))
- **HuggingFace token**: Optional, needed only for Llama 3 model access

### Generate Media Background Checks

```bash
python generate_media_background_checks.py \
    --predictions_folder your_output_folder \
    --dataset_file data/splits/dev.tsv
```

### Evaluate with Atomic Facts (FactScore-style)

```bash
python eval_with_atomics.py \
    --predictions_folder your_output_folder \
    --dataset_file data/splits/dev.tsv \
    --fact_folder data/splits/dev_facts
```

### Evaluate with Traditional Metrics (METEOR / ROUGE)

```bash
python eval_with_metrics.py \
    --predictions_folder your_output_folder \
    --dataset_file data/splits/dev.tsv \
    --reference_folder data/mbcs
```

### Generate Atomic Facts for Evaluation

```bash
python atomic_fact_generation_for_eval.py \
    --dataset_file data/splits/dev.tsv \
    --query_file data/queries.json \
    --fact_folder data/splits/dev_facts \
    --reference_folder data/mbcs
```

---

## Repository Structure

```
MediaBackgroundChecks/
├── README.md                                  # This file
├── paper.pdf                                  # Published paper (EMNLP 2024)
├── requirements.txt                           # Python dependencies
├── Background_check_example.png               # Banner image
├── generate_media_background_checks.py        # MBC generation pipeline (baseline)
├── eval_with_atomics.py                       # FactScore-style evaluation
├── eval_with_metrics.py                       # METEOR / ROUGE evaluation
├── atomic_fact_generation_for_eval.py         # Atomic fact generation for evaluation
├── utils/
│   └── html2lines.py                          # Web content extraction utility
└── data/
    ├── queries.json                           # 42 query templates for fact extraction
    ├── controversial_questions.json           # 10 controversial Q&A pairs (human eval)
    ├── misinfo_questions.json                 # 10 misinformation Q&A pairs (human eval)
    ├── mbcs/                                  # 6,709 media background checks
    │   ├── CNN.txt
    │   ├── The Guardian.txt
    │   ├── Natural News.txt
    │   └── ... (6,709 files)
    └── splits/
        ├── train.tsv                          # Training split (5,209 sources)
        ├── dev.tsv                            # Development split (500 sources)
        ├── test.tsv                           # Test split (1,000 sources)
        ├── dev_facts/                         # Atomic facts for dev evaluation
        │   └── ... (500 files, 9,541 facts)
        └── test_facts/                        # Atomic facts for test evaluation
            └── ... (1,000 files, 20,954 facts)
```

---

## Citation

If you use our dataset or code, please cite our paper:

```bibtex
@inproceedings{schlichtkrull-2024-generating,
    title = "Generating Media Background Checks for Automated Source Critical Reasoning",
    author = "Schlichtkrull, Michael Sejr",
    editor = "Al-Onaizan, Yaser  and
      Bansal, Mohit  and
      Chen, Yun-Nung",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2024",
    month = nov,
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.findings-emnlp.283/",
    doi = "10.18653/v1/2024.findings-emnlp.283",
    pages = "4927--4947",
}
```

---

## License

All credit for the creation of the background checks included in this dataset goes to the **Media Bias / Fact Check** team. Assessments of credibility and bias can change over time, and if you are trying to evaluate the credibility of a media outlet it is important to use the most recent information. For up-to-date versions of each background check, please visit [mediabiasfactcheck.com](https://mediabiasfactcheck.com/).

<br/>
<p align="center">
<a rel="license" href="http://creativecommons.org/licenses/by-nc/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc/4.0/">Creative Commons Attribution-NonCommercial 4.0 International License</a>.
</p>
