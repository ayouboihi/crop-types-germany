"""Average of the XGBoost and network answers (probabilities), per cut-off month."""
import numpy as np
for m in ("March", "April", "May", "June", "July", "August", "September"):
    np.save(f"data/proc/prob_mix_{m}.npy", (np.load(f"data/proc/prob_xgb_{m}.npy") + np.load(f"data/proc/prob_net_{m}.npy")) / 2)
