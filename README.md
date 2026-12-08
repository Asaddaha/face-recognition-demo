# Face Recognition Demo — Your Face Is the Password

Shows how face recognition decides "same person or not": turn a face into a list of numbers (a faceprint), compare distances, and match only below a threshold. Small stdlib-only Python demo with synthetic data. No API keys, no downloads, no real faces.

## How it works

1. **Enrol** — each known face is stored as a number vector (here: 8 synthetic numbers per person).
2. **Compare** — a new faceprint is compared with every enrolled one using Euclidean distance.
3. **Decide** — closest distance below the threshold (default 0.6) means a match; otherwise no match.

Honest limit: the vectors here are synthetic toys. Production face recognition first detects a face (e.g. with OpenCV) and then uses a trained neural network (e.g. `face_recognition` / InsightFace) to produce real embeddings — the enrol → distance → threshold idea stays exactly the same.

## Tech used

- Python (standard library only)

## How to run

```bash
# Demo: one match + one no-match
python main.py --demo

# Verify your own synthetic faceprint against the demo gallery
python main.py --verify 0.22,0.85,0.41,0.12,0.66,0.30,0.52,0.18
```

## Tests

```bash
python -m unittest
# or, with pytest installed:
pytest
```

## Related

- Face recognition explainer: [TikTok @tensoricaisolutions](https://www.tiktok.com/@tensoricaisolutions)
- More daily AI skills videos: [@tensoricaisolutions](https://www.tiktok.com/@tensoricaisolutions)
