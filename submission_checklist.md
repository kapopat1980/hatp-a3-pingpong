# Submission checklist — HATP-A3 ping-pong paper

## A. Must be completed by the authors (placeholders in paper and cover letter)
- [ ] Authors, affiliations, corresponding author, ORCID iDs
- [ ] Funding, CRediT contributions, competing interests
- [ ] AI-tool disclosure (written to match the target journal's policy)
- [ ] Repository URL for code/ and results/ (e.g. Zenodo DOI), then update "Data and code availability"
- [ ] Suggested reviewers (cover letter)
- [ ] **Verify** the hysteresis, a3-Offset and cellIndividualOffset ranges in 3GPP TS 38.331 (flag in Section 5, "Standards awareness"). A web search did not confirm them, so check the current spec text; the paper wording makes the point only conditionally.
- [ ] Author names in REFS.csv come from OpenAlex and use first-name initials; some diacritics were simplified. Check against the publisher pages.

## B. Rules check (done)
- [x] 40 references, all 2020–2026, all open access (OpenAlex status gold, diamond or hybrid with a free CC-BY or CC-BY-NC-ND article), each with DOI, OA evidence URL and Scopus source-check URL in REFS.csv. All 40 are cited in the text and all citations resolve.
- Rejected after checks: Computational Intelligence and Neuroscience (discontinued from Scopus), two papers with preprint-only (green) OA (Ad Hoc Networks 2025, Computer Communications 2025). Not added because the Scopus page could not be fetched (Elsevier and Wiley pages blocked): Computer Networks 2023 ping-pong analysis (hybrid OA; very relevant, worth adding once you confirm Scopus yourself), Systems and Soft Computing, Eng. Sci. Technol., Int. J. Netw. Manag.
- [x] All numbers in the text are generated from results/*.csv by code/build_manuscript.py. The abstract figures were spot-checked against summary_main.csv and significance_main.csv.
- [x] 30 test seeds (main), 20 per sweep point, dev seeds 1–6 kept separate, Holm-corrected paired Wilcoxon tests, 95% t-intervals.
- [x] paper.docx rendered to paper.pdf: 39 pages (12 pt, 1.5 spacing, 2.5 cm margins); 3 figures, 12 numbered tables, plus Sections 7.11 and 7.12 (real-data replays); Sections 7.7 (Protocol 2: DQN, HATP-F, HATP-S), 7.8 (sensitivity), 7.9 (cost weights), 7.10 (runtime), 7.11 (Utah replay), 7.12 (Vienna replay).
- [x] Negative findings reported (higher HOF rate, lower throughput, higher J than tuned fixed A3 at the default point).

## C. Scopus status of the references
Scopus status was checked from publisher or journal indexing pages, because SCImago was unreachable. Re-check each source title in Scopus Sources before submission.

## D. Target journals (all need a final check of Scopus status and SJR quartile on SCImago/Scopus Sources; I could not confirm quartiles from here)
| # | Journal | OA model / APC (as found) | Scope fit | Caveat |
|---|---|---|---|---|
| 1 | IEEE Open Journal of the Communications Society | Fully OA, CC BY 4.0. APC US$2,160 for 2026 submissions; 20% off for IEEE Society members, 5% for IEEE members (comsoc.org policies page) | Telecom systems and networks, wireless networks, machine learning for communications: best fit | Pages I fetched did not state Scopus indexing or quartile. Check. |
| 2 | IEEE Access | Fully OA, gold. APC US$2,160 for 2026 and US$2,245 for 2027 (open.ieee.org APC page) | Broad, all IEEE fields; fast review. Wireless papers are common. | Scope is general, and binary accept/reject review. Check quartile. |
| 3 | Sensors (MDPI) | Fully OA, CC BY. APC not found on the page I fetched, so check MDPI's APC page. CiteScore 9.4 shown on the journal page | Sensor networks and IoT in scope; wireless networks are not listed by name. Already the venue of many cited papers. | MDPI APC is usually among the highest of the three; check Q1 in the relevant category. |
Alternative if the authors accept a hybrid route: Computer Networks (Elsevier). I could not fetch its APC or OA page, so it is not recommended until checked.
Note: the OA-only rule applies to cited references, not to the target journal. The three journals above are fully OA anyway, and fees are real costs, so check institutional waivers or agreements.

## E. Files
paper.docx, paper.pdf, REFS.csv, DECISIONS.md, code/ (sim.py, methods.py, run.py, analysis.py, build_manuscript.py, build_docx.py), results/, figures/, cover_letter.docx, STATE.md, RESULTS_SUMMARY.md.
Rebuild: `python code/run.py test|sweep` → `python code/analysis.py` → `python code/build_manuscript.py` → `python code/build_docx.py`.
- [x] Done from EXPERIMENTS_TODO.md: items 1 and 2 (equal budget, multi-speed tuning) and item 4 (failure-aware HATP-F, negative result). Not done: items 3 (DQN, Kaggle), 5, 6, 7.
- [x] Also done: item 3 (DQN baseline, trained on Kaggle, tested on fresh seeds) and item 5 (sensitivity). Not done: 6 (realistic mobility/traces) and 7 (runtime table).
- [x] Also done: speed-conditioned HATP-S (no composite-cost gain), cost-weight sensitivity (Table 9), runtime table (Table 10). Remaining experiment: real measurement-data replay (needs a dataset from you).
- [ ] Add dataset authors and DOI for Zenodo record 19463551 (Data sources paragraph placeholder) and check the dataset's citation request.
- [ ] Vienna dataset paper (Sci. Data 2026) is cited only under Data sources; confirm Scientific Data's Scopus status yourself if you want it as a numbered reference (41).
- [x] Real-data checks done: Utah two-cell log (7.11) and Vienna LTE scanner log (7.12). Vienna data are macro LTE and about 98% from one operator.


## Update 2026-11-30: IEEE Access target
- [x] Main manuscript in IEEE Access two-column format: ieee/main.tex and main.pdf (18 pages, complete, under the 20-page guideline; no supplementary file needed).
- [ ] Replace ieeeaccess.cls / IEEEtran.cls / images with the official files from https://ieeeaccess.ieee.org/authors/preparing-your-article/ (our copy came from a public GitHub repository), recompile, check the layout.
- [ ] ORCID iD for the submitting author (public, populated profile) and for the co-author.
- [ ] Author biographies and photos (placeholders in main.tex).
- [ ] AI-use disclosure in the Acknowledgment (placeholder), naming the AI system; same wording in the cover letter.
- [ ] Select 3-10 keywords in the submission system (index terms are in main.tex).
- [ ] Verify Scopus status and quartile of IEEE Access on Scopus Sources/SCImago (not verified here).
- [ ] Reference check: no retracted references (not yet checked) and author names against publisher pages.
- [ ] Language proofread (IEEE Access rejects poorly written papers); optionally run Paperpal Preflight.
- [ ] Acronyms defined at first use: checked for the main acronyms; do a final read.
- [ ] Upload: LaTeX source + PDF with matching content, figures, cover letter.
