# Model weights

`.pth` files are not stored in git (see `.gitignore`). Put them here locally, or download them
from the GitHub Release / Hugging Face repo once published.

| file | model | notes |
|---|---|---|
| `eb_patch_classifier_cnn50_loss_combined2.pth` | CNN1 patch classifier, 50 px | default in `configs/tetrahymena_eb_40x.yaml` |
| `eb_patch_classifier_cnn50_loss_combined.pth` | CNN1 patch classifier, 50 px | earlier run |
| `best_patch_model_loss_combined.pth` | CNN1 patch classifier, 50 px | bare state_dict |
