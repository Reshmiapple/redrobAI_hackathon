# Redrob Hackathon — Candidate Ranker

Ranks 100 candidates from a 100K pool for a Senior AI Engineer role at a Series A startup.

## How to run

```bash
pip install numpy pandas scikit-learn scipy gensim
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

That's it. One command, no API calls, no GPU needed. Runs in ~65 seconds on a standard CPU.

## What it does

The ranker works in five stages:

**Stage 1 — Hard filter**
Drops obvious non-fits: less than 2 years experience, pure consulting careers (TCS, Infosys, Wipro etc.), completely wrong domains (marketing, HR, finance, civil engineering). Cuts 100K down to ~27K.

**Stage 2 — Dual recall pool**
Rather than scoring all 27K candidates, we build a recall pool using two methods in parallel:
- BM25 top-1500 (keyword match against the JD)
- LSA top-1500 (semantic match using TruncatedSVD)

Taking the union gives ~1900 candidates. This ensures we don't miss strong candidates who describe their work differently — someone who writes "text retrieval" instead of "semantic search" still makes the pool via LSA.

**Stage 3 — Five scoring axes**
Each candidate in the pool is scored on five independent dimensions:
- **Technical depth** — skill proficiency × endorsements × duration, weighted toward must-have skills (FAISS, Pinecone, BM25, sentence-transformers etc.) plus BM25 relevance score
- **Career impact** — months at product/startup companies, quantified achievements in job descriptions, seniority arc, education tier (IIT/IISc gets a small bonus), YoE band fit (5–9 years is ideal per JD)
- **Behavioral readiness** — recruiter response rate, notice period, GitHub activity, last active date, search appearances in last 30 days, location fit (Pune/Noida preferred per JD), salary expectation vs Series A budget
- **LSA semantic fit** — cosine similarity to JD in latent concept space
- **Word2Vec embedding fit** — skip-gram model trained on the recall pool only (this is what keeps runtime under 2 minutes — training on all 27K docs would take 3+ minutes)

**Stage 4 — RRF fusion**
Instead of a weighted sum (which requires tuning weights), we use Reciprocal Rank Fusion (k=60). Each axis independently ranks the pool, and RRF combines those rank lists. A candidate who sits at #400 on keywords but #2 on career impact and #1 on behavioral signals surfaces to the top. This is the same technique used in production search at Google and Microsoft.

**Stage 5 — Honeypot detection + output**
Five checks flag fake profiles: expert skills with zero months used, YoE inflation vs career timeline, total job months far exceeding stated experience, unendorsed expert claims. Honeypots are penalised multiplicatively on their RRF score and the worst cases are excluded from the top 100. Scores are then normalised to 0.45–0.98 and written to CSV.

## Design decisions worth noting

**Why BM25 from scratch?** No external rank_bm25 dependency means one less thing that can break in a sandboxed environment.

**Why Word2Vec on pool only?** Training on the full 27K filtered corpus takes 3+ minutes. Training on the ~1900-doc pool takes 8 seconds. Same semantic coverage since we only need embeddings for candidates we're actually scoring.

**Why RRF over weighted scoring?** Weighted sums require you to tune weights, and they're sensitive to score scale differences between axes. RRF uses only rank position, so a dominant signal in any axis can surface a candidate even if they score average on everything else.

**Why not a pretrained sentence transformer?** The spec prohibits model downloads during the ranking step. Word2Vec trained on-corpus is the right call here.

## Requirements

```
numpy
pandas
scikit-learn
scipy
gensim
```

Python 3.9+ works fine. No GPU. No internet access needed during ranking.

## Reproducing the submission

```bash
git clone https://github.com/YOUR_USERNAME/redrob-ranker
cd redrob-ranker
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

Runtime on a 4-core 16GB CPU machine: ~65 seconds.
