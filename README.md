# Task 5: Decision Trees and Random Forests

Elevate Labs AI & ML Internship — Task 5.

## What was done
- Trained a Decision Tree Classifier on a Heart Disease dataset and visualized it (`decision_tree_full.png`).
- Analyzed overfitting by varying `max_depth` from 1–14 and plotting train vs test accuracy (`overfitting_analysis.png`).
- Trained a Random Forest Classifier and compared its accuracy to the Decision Tree.
- Extracted and plotted feature importances from the Random Forest (`feature_importances.png`).
- Evaluated both models using 5-fold cross-validation.

## Files
- `task5_decision_trees_random_forest.py` — main script
- `heart.csv` — dataset used
- `decision_tree_full.png`, `overfitting_analysis.png`, `feature_importances.png` — output plots
- `results_summary.csv` — accuracy comparison table

## Tools
Python, scikit-learn, pandas, matplotlib

## How to run
```
pip install pandas numpy matplotlib scikit-learn
python task5_decision_trees_random_forest.py
```

## Results
| Model | Test Accuracy | CV Mean Accuracy |
|---|---|---|
| Decision Tree (Full) | 0.672 | – |
| Decision Tree (depth=5) | 0.672 | 0.739 |
| Random Forest | 0.689 | 0.782 |

Random Forest outperformed the single Decision Tree, showing the benefit of ensemble/bagging methods in reducing overfitting.
