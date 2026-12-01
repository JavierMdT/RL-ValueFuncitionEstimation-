import os
import time
import inspect
import itertools
import warnings
import tomllib
from datetime import datetime
import gymnasium as gym
import numpy as np
import torch

warnings.filterwarnings("ignore")

from src.models.mlp import Mlp
from src.models.simba import Simba, Simba_ablation
from src.models.simbav2 import Simbav2
from src.models.siren import Siren, SirenV2, SirenSimba, SirenSimbaV2
from src.models.f_decomposition import F_decomposition
from src.models.learned_ff import Lff, Clff
from src.utils import model_hyperparameters, show_dict, get_data, make_exp_weights_hist

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(DEVICE)

CURRENT_DIR = os.getcwd()
TOML_PATH = os.path.join(CURRENT_DIR, "configs", "experiment.toml")
with open(TOML_PATH, "rb") as f:
    config = tomllib.load(f)

BATCH_SIZE = config.get("BATCH_SIZE", 64)
WEIGHTS_DIR = os.path.join(CURRENT_DIR, "results", "weigths_distributions")

models_dict = {
    "Learned-FF": Lff,
}

envs_dict = {
    "MountainCar": "MountainCar-v0",
    "Pendulum": "Pendulum-v1",
}

exp_params = inspect.signature(make_exp_weights_hist).parameters
device_kwarg = {"device": device} if "device" in exp_params else {}

for model_name, model_class in models_dict.items():
    print(f"||||||| Weights Histograms with {model_name} on {device} |||||||", flush=True)

    for env_key, env_id in envs_dict.items():
        print(f"\n--- Environment: {env_key} ({env_id}) ---", flush=True)

        env = gym.make(env_id)
        env.reset()

        df_data = get_data(env_key, env)
        X = torch.tensor(df_data.iloc[:, :-1].values, dtype=torch.float32, device=device)
        Y_ground_truth = torch.tensor(df_data.iloc[:, -1].values, dtype=torch.float32, device=device)
        input_dim = X.shape[1]
        output_dim = 1

        model_config = model_hyperparameters(
            name=model_name,
            input_dim=input_dim,
            output_dim=output_dim,
            CURRENT_DIR=CURRENT_DIR,
        )

        normalized_config = {k: v if isinstance(v, list) else [v] for k, v in model_config.items()}
        keys = list(normalized_config.keys())
        combinations = list(itertools.product(*normalized_config.values()))
        valid_keys = inspect.signature(model_class.__init__).parameters.keys()

        for i, values in enumerate(combinations):
            current_config = dict(zip(keys, values))
            print(f"{'-'*10} Model hyperparameters ({env_key}) {'-'*10}", flush=True)
            show_dict(current_config)
            print("-" * 43, flush=True)

            lr = current_config.pop("lr")
            config_with_env = {**current_config, "env_name": env_id}
            filtered_config = {k: v for k, v in config_with_env.items() if k in valid_keys}

            start_t = time.perf_counter()

            hist_data = make_exp_weights_hist(
                model_class=model_class,
                X=X,
                Y=Y_ground_truth,
                lr=lr,
                batch_size=64,
                **device_kwarg,
                **filtered_config,
            )

            elapsed_time = time.perf_counter() - start_t
            print(f"Elapsed time: {elapsed_time}", flush=True)

            output_dir = os.path.join(WEIGHTS_DIR, model_name.upper(), env_key)
            os.makedirs(output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d")
            save_path = os.path.join(output_dir, f"{model_name}_{env_key}_config_{i}_{timestamp}.npz")

            np.savez(
                save_path,
                init_counts=hist_data["init"]["counts"],
                init_bin_edges=hist_data["init"]["bin_edges"],
                final_counts=hist_data["final"]["counts"],
                final_bin_edges=hist_data["final"]["bin_edges"],
            )

            print(f"Saved weights histogram for {model_name} on {env_key} (Config {i}).\n", flush=True)

        env.close()