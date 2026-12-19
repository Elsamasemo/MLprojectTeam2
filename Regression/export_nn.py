
import json
from pathlib import Path

import NeuralNetwork as NN
import NeuralNetworkConfig as config
import cleaning
#run export nn_

# --------------------------------------------------
# 1. Select the variant used during tuning
# --------------------------------------------------

name = "combo_top10"


# --------------------------------------------------
# 2. Apply the best hyperparameters (Trial 18)
# --------------------------------------------------

config.NETWORK.update({
"hidden_layer_sizes": (128,),
"activation": "relu",
"learning_rate_init": 0.0002504958148779157,
"alpha": 0.027154521302163087,
"batch_size": 128,
})

print("Tuned network configuration:")
print(config.NETWORK)


# --------------------------------------------------
# 3. Load data and variant options
# --------------------------------------------------

train, test = NN.load_variant(cleaning.OUT_DIR, name)

with open(Path(cleaning.OUT_DIR) / "variant_options.json", "r") as f:
    meta = json.load(f)

opts = meta[name]["options"]


# --------------------------------------------------
# 4. Export tuned model
# --------------------------------------------------
###calls export
result, predictor = NN.export_for_gui(
    name,
    opts,
    train,
    test,
    gui_name="nn_tuned"
)

print("\nTuned NN exported successfully!")
print("Result:", result)

