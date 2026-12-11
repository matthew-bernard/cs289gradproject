# Video script (about 2:30, hard limit 3:00)

Slides: `video/video-slides.pdf` (9 slides). About 350 words. Time estimates assume about 140 words per minute (2:30 in total); at a slower 120 words per minute it is about 2:55, still under the limit but close.

---

**Slide 1 · Title** (~10 s)

Hi, I'm Shiqi Yang. Our project, with Matthew Bernard, asks: can a small vision-language model learn from its own confident answers?

**Slide 2 · Motivation** (~19 s)

Post-training usually needs labels, which are expensive. A cheaper idea: let the model answer unlabeled questions, keep only the answers it's confident about, and fine-tune on them. The risk is that confident mistakes get reinforced. We asked whether this works for a small vision-language model.

**Slide 3 · Setup** (~19 s)

We used SmolVLM, a 500-million-parameter model, on ScienceQA: multiple-choice science questions with an image, like this map. In one forward pass, we read the probability of each option letter. The top letter is the model's answer, and its probability is the confidence.

**Slide 4 · Method** (~20 s)

The model answers about 6,000 training questions. We keep those with confidence above a threshold, tau, fine-tune on the model's own answers with LoRA, and test on 2,000 held-out questions. We compare with no filtering, and with an oracle: the same questions, but with the true answers.

**Slide 5 · Filtering gives cleaner pseudo-labels** (~12 s)

Filtering works as intended. At tau equals 0.9, the share of correct labels rises from 67 to 78 percent. But one in five kept labels is still wrong.

**Slide 6 · But training on them does not help** (~20 s)

Training on them doesn't help. Over three seeds, the filtered model scores 65.6 percent and the unfiltered one 65.7, the same as the base model. A stricter threshold even hurts. The oracle, with true labels, gains 11 points. So the training works; the labels are the problem.

**Slide 7 · Why? The model avoids answer A** (~23 s)

Why? The model avoids answer A. Here it's 99 percent sure of Ohio, but the answer is A, New York. A is correct for 35 percent of questions, but the model picks it only 15 percent of the time. Most wrong labels that pass our filter are A questions, so self-training makes it avoid A even more.

**Slide 8 · A second round makes it worse** (~15 s)

A second round makes this worse. The fine-tuned model is more confident in its mistakes, so almost twice as many wrong labels pass the same filter, and test accuracy drops to 64.7 percent.

**Slide 9 · Summary** (~12 s)

In short: the model's confident answers didn't improve it; true labels did. Self-training mostly reinforces what the model already believes, including its mistakes. Thanks for watching!

---

Where each number comes from (all in the final report):
- 67% → 78% label accuracy, 22% still wrong: Table 1, train split, τ = 0.9
- 65.6 / 65.7 / 65.8%, oracle +11 points, τ = 0.95 worse: Table 2
- Ohio vs. New York example: test question 1108, p(B) = 0.987
- 35% / 15% / "most" wrong labels (79%) are A: Section 6.4
- Almost twice as many wrong labels (876 → 1,604), 64.7%: Section 6.5
