# Annotation scheme

Read the [English annotation manual](manual_en.md) or download the
[English PDF](instruction_en.pdf). The [Polish handout](instrukcja.pdf) is also available.
For headline bounding boxes on scanned pages, use the [J4 Label Studio guide](label-studio-j4.md).

- **Unit:** one headline, judged without the article, as in Webis Clickbait 17 (Potthast et al. 2018).
  In the class set the unit is the title without its subtitle, to match web headlines.
- **Label:** clickbait TAK/NIE, no justification. Binary because annotators agree better on it
  than on a graded scale (Potthast et al.: κ 0.21 graded, 0.36 binary).
  The four devices in the guide (forward-reference, curiosity gap, direct address, emotional
  wording; Blom & Hansen 2015, Chakraborty et al. 2016) are decision criteria; one is enough for TAK.
- **Flag:** `nieczytelne` = 1 when OCR errors make the headline impossible to judge. These rows
  are left out of agreement and of the final labels. An empty label is missing, not NIE.
- **Hidden:** newspaper and year. Headlines are in random order.
- **Not judged:** truth, how serious the topic is, period spelling, propaganda as such.
- **Layout of batches:** three consecutive batches share the same 100 headlines, so every
  headline gets at least 3 independent labels whatever the turnout (`config/annotation.yaml`).
- **Agreement:** Krippendorff's α and Fleiss' κ, overall and per period. **Final label:** majority.

Class session 18.11.2026: 30 batches, 1000 headlines from 1918–45, 57 annotators.
Results: `reports/annotation/`. The periods after 1945 are labelled by the team
(`scripts/make_team_batch.py`).
