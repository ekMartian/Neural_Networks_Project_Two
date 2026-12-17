# MLP training and generalisation

Controlled experiments on what makes a small multilayer perceptron learn, and what
makes it generalise to data it has not seen. Each experiment changes one training
choice at a time: the activation function, the loss, the starting weights, the size
of the network and the amount of weight decay.

Course project (programming assignment 2) for BITS F445, Neural Networks and
Applications, at BITS Pilani, K K Birla Goa Campus. Write-up:
[ekmartian.tech/projects/mlp-generalization](https://ekmartian.tech/projects/mlp-generalization/).

## The task

Classify the operating condition of a simulated industrial machine (one of six
classes) from 24 anonymised sensor readings. There are 1,800 training rows and 1,800
validation rows. Features are standardised with the training split's mean and
standard deviation.

Every run trains from scratch for 120 epochs with plain SGD (batch size 64, no
momentum) and a fixed seed, so runs that share an initialisation start from the same
weights and see batches in the same order.

## Experiments and results

All numbers are validation accuracy at epoch 120, taken from the CSV files in this
repository.

| Part | Question | What was compared | Result |
|---|---|---|---|
| A | Which hidden activation learns best? | Identity, sigmoid, tanh, ReLU (24 → 32 → 6) | ReLU 72.44%, tanh 66.28%, sigmoid 60.94%, identity 60.28% |
| B | Does the loss function matter? | Cross-entropy vs quadratic cost | Cross-entropy 72.89%, quadratic 67.17% |
| C | How much do starting weights matter? | Small normal, large normal, Nielsen, Kaiming (24 → 64 → 32 → 6) | Nielsen 73.61%, Kaiming 71.72%, large normal 50.83%, small normal 31.78% |
| D | Does a bigger network help? | 8, 32, 64 → 32 and 128 → 128 hidden units | 8 → 32 units lifts validation from 61.78% to 72.11%; larger models stay near 72% while training accuracy climbs to 100%, so the largest overfits |
| E | Can L2 weight decay fix that? | Decay 0, 0.001, 0.01, 0.03, 0.1 on the 128 → 128 model | Decay 0.01 gives 76.50%, up from 72.56% with no decay |

A short golden-section search over weight decay between 0.005 and 0.02 found no
setting that beat 0.01 by a meaningful margin, so 0.01 was kept.

**Final model:** 24 → 128 → 128 → 6, ReLU, Kaiming-normal initialisation,
cross-entropy, SGD with learning rate 0.03 and weight decay 0.01. It classifies
1,377 of 1,800 validation rows correctly (76.50%). For submission it was retrained
on training and validation combined and exported to JSON.

![Validation curves for five weight-decay settings](part_e_results/validation_curves.png)

## Repository layout

| Path | Contents |
|---|---|
| `pa2.py` | All experiments, the confusion matrix, the weight-decay search and the final export |
| `final_submission/` | The submitted script and exported model (`final_model.json`) |
| `pa2_model.json` | The exported final model |
| `part_a_results/` … `part_e_results/` | Per-epoch metrics (`metrics.csv`) and plots for each part |
| `validation_results/` | Confusion matrix of the selected model on the validation set |
| `decay_search_results/` | Trials from the weight-decay search |
| `output/pdf/` | The report (Markdown) and the search figure |
| `PA2_experiment_walkthrough.md` | A part-by-part walkthrough of the runs and how to read them |
| `supporting_files/` | Data, JSON export helper and format checker supplied with the assignment |

## Running it

Requires Python 3 with PyTorch, NumPy, pandas, Matplotlib and scikit-learn.

```bash
pip install torch numpy pandas matplotlib scikit-learn

python pa2.py --part a        # or b, c, d, e; writes part_<x>_results/
python pa2.py --part matrix   # confusion matrix for the selected model
python pa2.py --part search   # weight-decay search
python pa2.py --part final    # retrain on all data and export pa2_model.json
```

Check an exported model against the validation set:

```bash
cd supporting_files
python check_model_json.py ../pa2_model.json
```

---

By [Arnav Kulshreshtha](https://ekmartian.tech).
