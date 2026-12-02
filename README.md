# Student Learning Resource Recommender

**Individual Recommender Systems Project, Option 44**
**Student:** Hans Onesmo

> A recommender system that suggests the next practice activities (ASSISTments) to each student. Three models are built and compared on a chronological split: a **Popularity baseline**, **Content-Based filtering** and **TruncatedSVD** matrix factorization. TruncatedSVD (128 components) is the best model with NDCG@10 = 0.412 and hit rate@10 = 72.8%.

## Contents

- [1 Summary](#1-summary)
- [2 Problem](#2-problem)
- [3 Dataset](#3-dataset)
- [4 Data cleaning and filtering](#4-data-cleaning-and-filtering)
- [5 Exploratory data analysis](#5-exploratory-data-analysis)
- [6 Method](#6-method)
- [7 Tuning TruncatedSVD](#7-tuning-truncatedsvd)
- [8 Results (test set)](#8-results-test-set)
- [9 Segment analysis](#9-segment-analysis)
- [10 Example recommendations](#10-example-recommendations)
- [11 Responsible recommendation](#11-responsible-recommendation)
- [12 Limitations](#12-limitations)
- [13 Conclusion](#13-conclusion)
- [14 Repository and how to run](#14-repository-and-how-to-run)
- [15 AI disclosure](#15-ai-disclosure)
- [16 References](#16-references)
- [17 Demo and dashboard](#17-demo-and-dashboard)

---

## 1. Summary

| Item | Result |
|---|---|
| Data | ASSISTments Combined Dataset 2009-10: 3,543 students, 3,251 assistments, 385,923 interactions (96.65% sparse) after filtering |
| Models | Popularity baseline, Content-Based filtering, TruncatedSVD |
| Evaluation | chronological per-student split (70/10/20), Precision, Recall, NDCG, Hit rate at K = 5 and 10, coverage, novelty, diversity, popularity bias, difficulty fit, 95% bootstrap intervals |
| Best model | **TruncatedSVD, k = 128: NDCG@10 = 0.412**, against 0.231 (Content-Based) and 0.040 (Popularity) |
| Recommendation | use TruncatedSVD as the main model, Content-Based as the fallback for new students and items, Popularity as the benchmark; show results to teachers, not directly to students |

## 2. Problem

Students face a very large catalogue of practice activities. For each student the system ranks activities they have **not yet practised** so that the ones they go on to practise appear near the top (Top-N).

| Concept | Definition |
|---|---|
| Item | an ASSISTment (a main math problem plus optional help steps) |
| User | a student (`user_id`) |
| Interaction | the student worked on the assistment at least once |
| Implicit signal | strength = log(1 + total attempts); first-attempt success is kept as a performance signal |

The dataset contains exercises only (no notes or videos), so the system recommends exercises.

## 3. Dataset

ASSISTments Combined Dataset 2009-10 from the ASSISTments research team (Worcester Polytechnic Institute): <https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data?authuser=0>. The raw file (121 MB) is not stored in this repository; download it and place it at `data/raw/assistments_2009_2010.csv`.

| Property | Value |
|---|---|
| Log rows / columns | 1,011,079 / 20 |
| Students / assistments / problems | 8,519 / 22,039 / 35,978 |
| Exact duplicate rows | 0 |
| Rows without skill label | 577,989 (57.2%) |
| Timestamp | none; `order_id` is documented as chronological and increases within every student, so it is the time axis |

| Brief requirement | Minimum | Raw data | After filtering | Met |
|---|---|---|---|---|
| Interactions | 10,000 | 1,011,079 log rows | 385,923 pairs | yes |
| Students | 500 | 8,519 | 3,543 | yes |
| Items | 500 | 22,039 | 3,251 | yes |

## 4. Data cleaning and filtering

| Step | Rows before | Rows after | Note |
|---|---|---|---|
| Drop missing ids / exact duplicates | 1,011,079 | 1,011,079 | none found |
| Drop survey rows (not exercises) | 1,011,079 | 1,010,690 | 389 removed |
| Clip `attempt_count` to [1, 10] | 1,010,690 | 1,010,690 | 27,136 values changed |
| Invalid response times set to missing | 1,010,690 | 1,010,690 | 570 values |
| Aggregate to one row per student and assistment | 1,010,690 | 709,019 | strength = log(1 + attempts) |
| Filter: assistments with at least 50 students, students with at least 20 assistments | 709,019 | 385,923 | 3,543 students, 3,251 items |

Filtering keeps 54.4% of the pairs and 3,543 of 8,519 students. It is needed because every student must have enough history to be split into train, validation and test, and a factorization cannot learn about an item that almost nobody tried.

## 5. Exploratory data analysis

| Measure | Value |
|---|---|
| Students / assistments / interactions | 3,543 / 3,251 / 385,923 |
| Sparsity (density) | 96.65% (3.35%) |
| Assistments per student (mean / median / max) | 108.9 / 52 / 966 |
| Students per assistment (mean / median / max) | 118.7 / 93 / 716 |
| Average first-attempt success | 0.713 |
| Share of interactions in the most popular 10% of assistments | 25.7% |
| Schools / teachers / classes | 42 / 95 / 151 |
| Assistments with a skill label | 50.2% |

![Distributions](images/eda_distributions.png)
*Figure 1. Assistments per student, long tail of students per assistment, and first-attempt success per pair.*

![Metadata](images/eda_metadata.png)
*Figure 2. Interactions by answer type, problem-set type and tutor mode.*

![Success](images/eda_success.png)
*Figure 3. Average success per student and per assistment (a difficulty proxy).*

**Observations.** Activity is uneven (median 52 assistments, maximum 966). The most popular 10% of assistments hold 25.7% of interactions, a moderate concentration. Schools differ greatly in size (median 24 students, maximum 744), so accuracy is later checked by school size. Only about half of the assistments carry a skill label, which limits the content features. Assignments belong to a teacher and class, so many interactions reflect what was assigned, not what a student chose.

## 6. Method

### 6.1 Chronological split
For each student, assistments are ordered by the time of the first attempt: the earliest 70% are training data, the next 10% validation and the latest 20% test.

| Split | Pairs | Students | Assistments |
|---|---|---|---|
| Train | 270,281 | 3,543 | 3,188 |
| Validation | 38,494 | 3,543 | 2,785 |
| Test | 77,148 | 3,543 | 2,828 |

The notebook checks that every pair is in exactly one split and that every student's test block starts after their training block. Settings are chosen on validation; all models are then refitted on train + validation and tested once. Items a student already practised are never recommended, and a recommendation counts as relevant if the student practised it in the test block.

### 6.2 The three models

| Model | Idea |
|---|---|
| **Popularity baseline** | score = number of training students who practised the assistment; the same ranking for everyone, minus what the student already practised |
| **Content-Based filtering** | each assistment is a vector of one-hot problem-set type, answer type, tutor mode and problem set plus the 150 most frequent skills (each block L2-normalised, 509 features); a student profile is the mean vector of practised assistments; rank by cosine similarity |
| **TruncatedSVD** | factorize the student x assistment strength matrix with `sklearn.decomposition.TruncatedSVD` (`random_state = 4060`); score = low-rank reconstruction, so assistments that students with similar practice patterns did score high; components tuned on validation |

### 6.3 Evaluation measures
* **Accuracy:** Precision@K, Recall@K, NDCG@K, Hit rate@K for K = 5 and 10. MAE and RMSE are not used because the signal is implicit engagement, so the models rank and do not predict ratings.
* **Beyond accuracy:** catalogue coverage; novelty (mean -log2 popularity); intra-list diversity (1 - mean cosine similarity inside a list); popularity bias (average popularity percentile and head share, the share of recommendations from the 20% most popular assistments); difficulty fit (`rate_gap`, the mean absolute difference between an assistment's usual success and the student's own success, lower is closer to the student's level).
* **Statistics:** 95% bootstrap confidence intervals over students, plus paired intervals for differences between models.

## 7. Tuning TruncatedSVD

| Components | Explained variance | NDCG@10 | Recall@10 | Hit@10 | Coverage | Diversity |
|---|---|---|---|---|---|---|
| 16 | 0.514 | 0.179 | 0.192 | 0.371 | 0.404 | 0.449 |
| 32 | 0.609 | 0.288 | 0.306 | 0.534 | 0.543 | 0.405 |
| 64 | 0.681 | 0.377 | 0.400 | 0.651 | 0.680 | 0.367 |
| **128** | **0.750** | **0.397** | **0.417** | **0.686** | **0.739** | **0.386** |

*Table: validation results (K = 10).*

![SVD variance](images/svd_explained_variance.png)
*Figure 4. Cumulative variance of the matrix captured by the first k components.*

Accuracy rises with more components, but the gains shrink (+0.089 from 32 to 64, +0.020 from 64 to 128). **The best value, 128, is the largest tried**, so a wider grid might add a little; the grid was fixed in advance and is reported as is.

## 8. Results (test set)

### 8.1 Ranking accuracy

| Model | K | Precision | Recall | NDCG | Hit rate |
|---|---|---|---|---|---|
| Popularity | 5 | 0.035 | 0.020 | 0.035 | 0.118 |
| Popularity | 10 | 0.033 | 0.037 | 0.040 | 0.163 |
| Content-Based | 5 | 0.225 | 0.127 | 0.245 | 0.409 |
| Content-Based | 10 | 0.161 | 0.166 | 0.231 | 0.445 |
| TruncatedSVD | 5 | 0.399 | 0.236 | 0.416 | 0.646 |
| **TruncatedSVD** | **10** | **0.311** | **0.328** | **0.412** | **0.728** |

### 8.2 Beyond accuracy (K = 10)

| Model | Coverage | Novelty | Diversity | Avg popularity pct | Head share | Item success | Gap to level |
|---|---|---|---|---|---|---|---|
| Popularity | 0.010 | 2.80 | 0.503 | 0.998 | 1.000 | 0.719 | 0.212 |
| Content-Based | 0.694 | 5.90 | 0.155 | 0.505 | 0.216 | 0.697 | 0.205 |
| **TruncatedSVD** | **0.770** | 5.11 | 0.399 | 0.626 | 0.358 | 0.656 | **0.195** |

The students' own average first-attempt success is 0.655.

![Model comparison](images/model_comparison.png)
*Figure 5. Accuracy, coverage and diversity, and popularity bias and difficulty gap at K = 10.*

### 8.3 Is the difference real?

| Model | NDCG@10 | 95% CI |
|---|---|---|
| Popularity | 0.0399 | 0.0362 to 0.0439 |
| Content-Based | 0.2308 | 0.2206 to 0.2413 |
| TruncatedSVD | 0.4117 | 0.3997 to 0.4237 |

Paired differences: TruncatedSVD minus Content-Based = 0.181 (95% CI 0.169 to 0.193); Content-Based minus Popularity = 0.191 (95% CI 0.180 to 0.202); TruncatedSVD minus Popularity = 0.372 (95% CI 0.359 to 0.385). All exclude zero.

**Reading the results.** TruncatedSVD is best on every ranking measure at both K values; its NDCG@10 is about 10 times the baseline and 1.8 times content-based filtering. Content-Based gives the most novel items but very narrow lists (diversity 0.155), the typical filter-bubble pattern. Popularity covers about 1% of the catalogue and takes all its items from the popular head. The items SVD recommends have a usual success of 0.656, almost the same as the students' own average (0.655), and the smallest gap to level.

## 9. Segment analysis

![Segments](images/results_ci_segments.png)
*Figure 6. NDCG@10 with bootstrap intervals, by student history length and by school size.*

| NDCG@10 by history (students per group: 1,181) | Light (16-30 items) | Medium (30-63) | Heavy (63-773) |
|---|---|---|---|
| Popularity | 0.053 | 0.042 | 0.025 |
| Content-Based | 0.304 | 0.184 | 0.205 |
| TruncatedSVD | 0.513 | 0.415 | 0.308 |

| NDCG@10 by school size | Small (1,126) | Medium (1,126) | Large (1,126) | Unknown (165) |
|---|---|---|---|---|
| Popularity | 0.051 | 0.062 | 0.006 | 0.043 |
| Content-Based | 0.238 | 0.164 | 0.255 | 0.469 |
| TruncatedSVD | 0.410 | 0.326 | 0.477 | 0.561 |

All models do best for students with the shortest histories, probably because long-history students have already practised much of what is typical and have longer, more varied held-out blocks (not tested). Even the lightest group has at least 16 training assistments, so a true cold start was not evaluated. TruncatedSVD is best in every group, but its accuracy is uneven across school sizes (0.326 to 0.477). Popularity is nearly useless in large schools (0.006). The unknown-school group is small and should not be over-read.

## 10. Example recommendations

Student 71016 (20 training assistments, own average success 0.72); Top-5 from each model fitted on training data:

| Rank | Popularity | Content-Based | TruncatedSVD |
|---|---|---|---|
| 1 | A11948 (fill_in_1) | A27840: Median | A45721 (choose_1) |
| 2 | A15844: Equivalent Fractions | A12366: Median | A21624: Histogram as Table or Graph |
| 3 | A15792: Proportion | A27587: Mean | A21583: Mean |
| 4 | A12330 (choose_1) | A25500: Mean | A62145 (choose_n) |
| 5 | A57635 (choose_1) | A27515 (choose_1) | A1100: Scatter Plot |

The popularity list is identical for everyone, the content-based list stays on one topic (the first four are Median or Mean assistments), and the SVD list mixes topics. The full lists for every student are in `results/dashboard_data.json` and the dashboard.

## 11. Responsible recommendation

| Issue | Evidence from this project | Mitigation |
|---|---|---|
| Popularity bias | Popularity covers 1% of the catalogue and takes 100% of its items from the popular head; even SVD takes 36% from it | coverage or novelty re-ranking; monitor head share |
| Filter bubble | Content-Based diversity is 0.155, so students get more of the same skill | diversity-aware re-ranking; mix in the SVD list |
| Fairness across schools | SVD NDCG@10 ranges from 0.326 (medium schools) to 0.477 (large schools) | report results per group in every release; collect more data for under-served groups |
| Engagement is not learning | models learn what students practised, not what improved understanding; the average gap to a student's level is about 0.19 | recommendations support a teacher's judgement; test learning outcomes |
| Cold start and who is left out | 58% of students (4,976 of 8,519) had fewer than 20 assistments and were excluded | content-based or popularity fallback for new students |
| Privacy | the data concerns school students | pseudonymous IDs only; consent, teacher-only access, an explanation for each recommendation |

## 12. Limitations

* No timestamps: `order_id` is used as the time axis (documented as chronological).
* Assignments belong to a teacher and class, so accuracy partly reflects what was assigned together, not free student choice.
* Offline evaluation only: it shows prediction of later practice, not learning gains.
* Only students with at least 20 assistments (3,543 of 8,519) and 54.4% of the pairs are covered; only 50.2% of assistments have skill labels.
* The best SVD size (128) was the edge of the tuning grid; one split and one seed, so the intervals reflect variation across students only.
* The dashboard's proficiency bands are illustrative cut-offs on average first-attempt success, not an official scale.

## 13. Conclusion

TruncatedSVD (k = 128) is the recommended model: NDCG@10 of 0.412 against 0.231 and 0.040, a hit rate of 72.8% at K = 10, 77.0% catalogue coverage, and the best result in every history and school group. Content-based filtering is kept as the fallback for new students and items, and popularity as the benchmark. **Next steps:** wider component grids, using the success signal, testing on genuinely new students, and a classroom study of learning outcomes.

## 14. Repository and how to run

```
README.md
requirements.txt
notebook/DSA4060XA_ASSISTments_Final_3Models.ipynb   full pipeline with outputs
src/recommender.py                                   data helpers, 3 models, evaluation
app/app.py                                           Streamlit demo
dashboard/recommender_dashboard.html                 teacher dashboard
results/                                             metrics CSVs, confidence intervals, dashboard_data.json
images/                                              figures
data/cleaned/                                        interactions, items, students, splits
report/PROJECT_REPORT.pdf                            written report
```

1. `pip install -r requirements.txt`
2. Put `assistments_2009_2010.csv` in `data/raw/` (or next to the notebook).
3. Run the notebook top to bottom (about 3 minutes on Colab); it writes `project_outputs.zip` with all results.
4. Dashboard: open `dashboard/recommender_dashboard.html`. App: `streamlit run app/app.py`.

Reproducibility: seed 4060; Python 3.13, numpy 2.4, pandas 2.2, scikit-learn 1.6 (see `results/run_info.json`).

## 15. AI disclosure

Helped by **GitHub Copilot** for code suggestions, debugging, and README drafting.

## 16. References

* Feng, M., Heffernan, N. and Koedinger, K. (2009). Addressing the assessment challenge with an online system that tutors as it assesses. *User Modeling and User-Adapted Interaction*, 19(3), 243-266.
* ASSISTments Combined Dataset 2009-10: <https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data?authuser=0>.

## 17. Demo and dashboard

**What it is.** A teacher-facing dashboard modelled on a class-overview layout. It runs entirely in the browser from one HTML file (no server, no internet needed) and reads the recommendations exported by the notebook.

**What you can do in it**
* Pick a class and see total, struggling and excelling students, class progress, a proficiency donut, top students and a performance gauge.
* Open any student (button or ID search) to see their recent practice and the Top-10 assistments from each of the three models, with badges showing where the models agree.
* Open *Model Evaluation* for the test-set tables, confidence intervals and the history and school-size breakdowns.
* Read the *About & Ethics* page for how to interpret the bands and the responsible-use notes.

Recommendations in the demo come from models refitted on all interactions; the accuracy figures come from the chronological test split. Proficiency bands are illustrative, and only pseudonymous student IDs are shown.

**Hosted demo link:** [PASTE THE LINK HERE](PASTE_LINK_HERE)

*(Host `dashboard/recommender_dashboard.html` for free with GitHub Pages: in the repository go to Settings, Pages, choose the main branch and the folder holding the file, then paste the resulting URL above. If you host the Streamlit app instead, paste its Streamlit Community Cloud URL.)*

![App screenshot](images/app_screenshot.png)
*(Add your own screenshot as `images/app_screenshot.png`.)*
