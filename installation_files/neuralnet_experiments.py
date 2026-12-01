from random import random
import numpy as np
import os
import pickle
import tempfile
import logging

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, Subset, random_split
except ImportError:
    raise ValueError(
        "PyTorch is not installed. This experiment requires PyTorch.")

from tqdm import tqdm

import gsim
from gsim.gfigure import GFigure
from gsim.include.neural_net import NeuralNet, WarmupCosineMinLRScheduler, WeightedLoss
from gsim.include.neural_net.data_adapter import AdaptationSpec, DataAdapter
from gsim.include.neural_net.normalizers import (
    MultiFeatNormalizer,
    StdFeatNormalizer,
    IntervalFeatNormalizer,
    IdentityFeatNormalizer,
)

np.random.seed(0)
torch.manual_seed(0)


class ExperimentSet(gsim.AbstractExperimentSet):

    # Simple experiment where a neural network is trained and tested
    @staticmethod
    def experiment_1001(l_args):

        class ExampleDataset(Dataset):

            def __init__(self, num_examples):
                self.num_examples = num_examples
                self.m_feat = torch.randn(num_examples, 2)
                self.m_targets = torch.sum(
                    self.m_feat, dim=1,
                    keepdim=True) + 0.5 * torch.randn(num_examples, 1)

            def __len__(self):
                return self.num_examples

            def __getitem__(self, ind):
                return self.m_feat[ind], self.m_targets[ind]

        class ExampleNet(NeuralNet):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fc = nn.Linear(2, 1)
                self.initialize()

            def forward(self, x):
                return self.fc(x)

        dataset = ExampleDataset(10000)
        net = ExampleNet()

        f_loss = lambda m_pred, m_targets: torch.mean(
            (m_targets - m_pred)**2, dim=1)

        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
        training_history = net.fit(
            dataset,
            f_loss=f_loss,
            optimizer=optimizer,
            val_split=0.4,
            num_steps_report_training_loss=1000,
            num_steps_eval=100,  # This is required to plot the validation loss. 
            num_steps=1000,
            batch_size=200,
        )
        d_metrics = net.evaluate(dataset, batch_size=32, f_loss=f_loss)
        print(d_metrics)
        return net.plot_training_history(training_history,
                                         logx=True,
                                         logy=True)

    # Simple experiment to illustrate learning rate scheduler usage
    @staticmethod
    def experiment_1002(l_args):

        class ExampleDataset(Dataset):

            def __init__(self, num_examples):
                self.num_examples = num_examples
                self.m_feat = torch.randn(num_examples, 2)
                self.m_targets = torch.sum(
                    self.m_feat, dim=1,
                    keepdim=True) + 0.5 * torch.randn(num_examples, 1)

            def __len__(self):
                return self.num_examples

            def __getitem__(self, ind):
                return self.m_feat[ind], self.m_targets[ind]

        class ExampleNet(NeuralNet):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fc = nn.Linear(2, 1)
                self.initialize()

            def forward(self, x):
                return self.fc(x)

        torch.manual_seed(0)
        np.random.seed(0)
        dataset = ExampleDataset(1000)
        net = ExampleNet()

        f_loss = lambda m_pred, m_targets: torch.mean(
            (m_targets - m_pred)**2, dim=1)

        optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
        # There is a great difference in training speed when using the scheduler.
        # Try setting it to None and comparing the results.
        lr_scheduler = WarmupCosineMinLRScheduler(
            optimizer,
            warmup_steps=15,
            total_steps=500,
            min_lr=1e-4,
        )
        d_training_history = net.fit(
            dataset,
            f_loss=f_loss,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            num_steps_report_training_loss=10,
            val_split=0.2,
            num_steps=500,
            batch_size=200,
        )
        d_metrics = net.evaluate(dataset, batch_size=32, f_loss=f_loss)
        print(d_metrics)
        return net.plot_training_history(d_training_history,
                                         logx=True,
                                         logy=True)

    # WIP: set the parameters and target function properly.
    # Experiment that illustrates how to use normalization with NeuralNet
    @staticmethod
    def experiment_1003(l_args):

        class MyDataset(Dataset):

            def __init__(self, num_examples):
                self.num_examples = num_examples
                self.m_feat = 300 + 5 * torch.randn(num_examples, 20)
                self.m_targets = MyDataset.target_fun(
                    self.m_feat) + 100 * torch.randn(num_examples, 1)

            @staticmethod
            def target_fun(m_feat: torch.Tensor) -> torch.Tensor:
                # m_feat is num_examples x 20
                m_feat = (m_feat[:, :10] -
                          300)**2 / 10 + 0.5 * m_feat[:, 10:] + 20
                return torch.sum(m_feat, dim=1, keepdim=True)

            def __len__(self):
                return self.num_examples

            def __getitem__(self, ind):
                return self.m_feat[ind], self.m_targets[ind]

        def plot_data_distribution(dataset: MyDataset) -> GFigure:
            G = GFigure(xlabel="Feature value",
                        ylabel="Histogram",
                        num_subplot_columns=1)
            G.add_histogram_curve(
                data=dataset.m_feat.numpy().flatten(),
                hist_args={
                    'bins': 50,
                    'density': True
                },
            )
            G.next_subplot(xlabel="Target value", ylabel="Histogram")
            G.add_histogram_curve(
                data=dataset.m_targets.numpy().flatten(),
                hist_args={
                    'bins': 50,
                    'density': True
                },
            )
            print(f"Target variance = {dataset.m_targets.var().item()}")

            return G

        class MyNet(NeuralNet):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fc1 = nn.Linear(20, 100)
                self.fc2 = nn.Linear(100, 100)
                self.fc3 = nn.Linear(100, 1)
                self.initialize()

            def forward(self, x):
                x = self.fc1(x)
                x = torch.relu(x)
                x = self.fc2(x)
                x = torch.relu(x)
                x = self.fc3(x)
                return x

        def compare_unnormalized_losses():
            hist = l_nets[0]["history"]
            ema = hist.compute_train_loss_me()
            lt_vals = [(s, ema[s])
                       for s in hist.l_reported_train_loss_me_steps]
            last_val = lt_vals[-1][1]
            G = GFigure(xlabel="Epoch",
                        ylabel="Loss",
                        ylim=(.8 * last_val, 1.5 * last_val))
            G.add_curve(
                xaxis=[t[0] for t in lt_vals],
                yaxis=[t[1] for t in lt_vals],
                legend=f"Unnormalized training loss of {l_nets[0]['name']}",
                styles="b-")
            lt_vals = l_nets[0]["history"].l_val_loss
            G.add_curve(
                xaxis=[t[0] for t in lt_vals],
                yaxis=[t[1] for t in lt_vals],
                legend=f"Unnormalized validation loss of {l_nets[0]['name']}",
                styles="b--")
            G.next_subplot(xlabel="Epoch", ylabel="Loss")
            lt_vals = l_nets[1]["history"].l_unnormalized_train_loss
            G.add_curve(
                xaxis=[t[0] for t in lt_vals],
                yaxis=[t[1] for t in lt_vals],
                legend=f"Unnormalized training loss of {l_nets[1]['name']}",
                styles="r-")
            lt_vals = l_nets[1]["history"].l_unnormalized_val_loss
            G.add_curve(
                xaxis=[t[0] for t in lt_vals],
                yaxis=[t[1] for t in lt_vals],
                legend=f"Unnormalized validation loss of {l_nets[1]['name']}",
                styles="r--")
            return G

        torch.manual_seed(0)
        np.random.seed(0)

        dataset = MyDataset(10000)

        num_epochs = 50

        d_unnormalized = {
            "name": "Unnormalized network",
            "model": MyNet(),
            "lr": 0.01,
            "weight_decay": 0,
            "num_epochs": num_epochs
        }

        d_normalized = {
            "name": "Normalized network",
            "model": MyNet(normalizer="both"),
            "lr": 5e-3,  #0.5
            "weight_decay": 1,
            "num_epochs": num_epochs
        }

        l_nets = [d_unnormalized, d_normalized]

        f_loss = lambda m_pred, m_targets: torch.mean(
            (m_targets - m_pred)**2, dim=1)

        l_G = []
        for d_net in l_nets:
            print(f"Training {d_net['name']}")
            net: NeuralNet = d_net["model"]
            optimizer = torch.optim.AdamW(net.parameters(),
                                          lr=d_net["lr"],
                                          weight_decay=d_net["weight_decay"])

            d_training_history = net.fit(
                dataset,
                f_loss=f_loss,
                optimizer=optimizer,
                val_split=0.2,
                num_epochs=d_net["num_epochs"],
                batch_size=200,
                eval_unnormalized_losses=True,
                num_steps_eval=302,
                num_steps_report_training_loss=305,
            )
            d_net["metrics"] = net.evaluate(dataset,
                                            batch_size=32,
                                            f_loss=f_loss)
            d_net["history"] = d_training_history

            l_G_now: list[GFigure] = net.plot_training_history(
                d_training_history)
            for G in l_G_now:
                main_subplot = G.l_subplots[0]
                if main_subplot:
                    main_subplot.title = d_net["name"]
            l_G += l_G_now

        gsim.gfigure.title_to_caption = False

        l_G += [plot_data_distribution(dataset)]
        for d_net in l_nets:
            print(f"Metrics for {d_net['name']}:")
            print(d_net["metrics"])

        G = compare_unnormalized_losses()
        l_G += [G]
        return l_G

    # Simple experiment where a neural network is trained to learn a 1D
    # function in multiple sessions. Demonstrates saving/loading.
    @staticmethod
    def experiment_1004(l_args):

        class MyDataset(Dataset):

            def __init__(self, num_examples, fun):
                self.num_examples = num_examples
                self.m_feat = 10 + 20 * torch.rand(num_examples, 1)
                self.m_targets = fun(self.m_feat) + torch.randn(
                    num_examples, 1)

            def __len__(self):
                return self.num_examples

            def __getitem__(self, ind):
                return self.m_feat[ind], self.m_targets[ind]

        class MyNet(NeuralNet):

            def __init__(self, dim_hidden=30, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fc1 = nn.Linear(1, dim_hidden)
                self.fc2 = nn.Linear(dim_hidden, 1)
                self.initialize()

            def forward(self, x):
                x = self.fc1(x)
                x = torch.relu(x)
                x = self.fc2(x)
                return x

        def train(net: NeuralNet, num_steps):
            optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
            lr_scheduler = WarmupCosineMinLRScheduler(
                optimizer,
                warmup_steps=100,
                total_steps=180,
                min_lr=5e-5,
            )
            return net.fit(train_dataset,
                           f_loss=f_loss,
                           optimizer=optimizer,
                           lr_scheduler=lr_scheduler,
                           dataset_val=val_dataset,
                           num_steps=num_steps,
                           batch_size=200,
                           num_steps_report_training_loss=1,
                           num_steps_eval=1,
                           num_steps_checkpoint=20)

        def plot_data():
            preds = [
                float(p[0])
                for p in net.predict(test_dataset, no_targets=False)
            ]
            feat = [float(data[0]) for data in test_dataset]
            true_target = [float(data[1]) for data in test_dataset]

            G = GFigure(xlabel="Feature", ylabel="Target")
            G.add_curve(feat, true_target, legend="True target", styles="r.")
            G.add_curve(feat, preds, legend="Prediction", styles="kx")
            return G

        import tempfile
        folder = tempfile.mkdtemp(prefix="neural_net_")

        fun = lambda m_x: 5 * torch.sin(2 * np.pi * m_x / 20)

        torch.manual_seed(0)
        np.random.seed(0)
        train_dataset = MyDataset(10, fun=fun)
        val_dataset = MyDataset(1000, fun=fun)
        test_dataset = MyDataset(100, fun=fun)
        dim_hidden = 3000
        net = MyNet(dim_hidden=dim_hidden, normalizer="both", nn_folder=folder)

        f_loss = lambda m_pred, m_targets: torch.mean(
            (m_targets - m_pred)**2, dim=1)
        training_history = train(net, num_steps=35)
        d_metrics = net.evaluate(train_dataset, batch_size=32, f_loss=f_loss)
        print(d_metrics)

        # We load the network from disk and keep training it
        net = MyNet(dim_hidden=dim_hidden, normalizer="both", nn_folder=folder)
        training_history = train(net, num_steps=60)
        training_history = train(net, num_steps=100)
        training_history = train(net, num_steps=50)
        # Delete the lr_scheduler file to restart the learning rate schedule
        os.remove(os.path.join(folder, "lr_scheduler.pth"))
        training_history = train(net, num_steps=50)
        l_G = net.plot_training_history(training_history)
        l_G += [plot_data()]

        return l_G

    # Experiment demonstrating MultiFeatNormalizer with linear regression on
    # feature vectors
    @staticmethod
    def experiment_1005(l_args):
        """
        This experiment creates a dataset with feature vectors where each
        feature has different characteristics (scale, range, etc.). It then
        performs linear regression using MultiFeatNormalizer to normalize
        different features appropriately, comparing normalized vs unnormalized
        approaches.
        """

        class FeatureVectorDataset(Dataset):
            """Dataset with feature vectors having different characteristics."""

            def __init__(self, num_examples):
                self.num_examples = num_examples

                # Create features with different scales and ranges:
                # Feature 0: Small values around 0 (already normalized-ish)
                feat_0 = torch.randn(num_examples, 1)

                # Feature 1: Large values with high mean
                feat_1 = 500 + 100 * torch.randn(num_examples, 1)

                # Feature 2: Values in [0, 100] range
                feat_2 = 100 * torch.rand(num_examples, 1)

                # Feature 3: Binary-like feature
                feat_3 = torch.randint(0, 2, (num_examples, 1)).float()

                # Concatenate all features
                self.m_feat = torch.cat([feat_0, feat_1, feat_2, feat_3],
                                        dim=1)

                # Linear target function: y = 2*x0 + 0.5*x1 + 3*x2 - 10*x3 + noise
                self.m_targets = (2 * self.m_feat[:, 0:1] +
                                  0.5 * self.m_feat[:, 1:2] +
                                  3 * self.m_feat[:, 2:3] -
                                  10 * self.m_feat[:, 3:4] +
                                  5 * torch.randn(num_examples, 1))

            def __len__(self):
                return self.num_examples

            def __getitem__(self, ind):
                return self.m_feat[ind], self.m_targets[ind]

        class LinearRegressionNet(NeuralNet):
            """Simple linear regression network (no hidden layers)."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fc = nn.Linear(4, 1)  # 4 input features, 1 output
                self.initialize()

            def forward(self, x):
                return self.fc(x)

        normalizer = MultiFeatNormalizer(
            input_normalizers=[
                IdentityFeatNormalizer(),  # Feature 0: already well-scaled
                StdFeatNormalizer(
                ),  # Feature 1: standardize (remove mean, divide by std)
                IntervalFeatNormalizer(
                    interval=(0, 1)),  # Feature 2: scale to [0,1]
                IdentityFeatNormalizer(),  # Feature 3: binary, keep as is
            ],
            targets_normalizers=[
                StdFeatNormalizer(),  # Standardize target
            ],
            batch_size=32)

        # Create dataset
        torch.manual_seed(42)
        np.random.seed(42)
        dataset = FeatureVectorDataset(5000)

        net: NeuralNet = LinearRegressionNet(normalizer=normalizer)

        d_training_history = net.fit(
            dataset,
            optimizer=torch.optim.Adam(net.parameters(), lr=0.01),
            val_split=0.2,
            num_epochs=20,
            batch_size=128,
            f_loss=lambda m_pred, m_targets: torch.mean(
                (m_targets - m_pred)**2, dim=1),
            eval_unnormalized_losses=True,
        )

        return net.plot_training_history(d_training_history,
                                         first_step_to_plot=10)

    # Experiment illustrating DataAdapter.adapt_input.
    #
    # Scenario: the raw dataset contains 1-D signals (time series). Feature
    # extraction is performed by SignalAdapter, which computes the mean and
    # standard deviation of each signal, reducing the 50-sample input to a
    # 2-element feature vector.  The network is then trained to predict the
    # target from those two features.
    #
    # The experiment highlights two usage modes:
    #   (a) On-the-fly extraction: pass the raw dataset directly to fit().
    #       NeuralNet applies adapt_input automatically in the data loader.
    #   (b) Pre-computed extraction: call load_or_create_preprocessed_dataset()
    #       to materialise and cache the feature vectors on disk, then pass the
    #       cached dataset to fit().  Useful when adapt_input is expensive.
    @staticmethod
    def experiment_1006(l_args):

        # ------------------------------------------------------------------
        # Dataset: each item is a (signal, target) pair.
        #   signal  : Tensor of shape (50,)  — a noisy sinusoid
        #   target  : Tensor of shape (1,)   — amplitude of the sinusoid
        # ------------------------------------------------------------------
        class RawSignalDataset(Dataset):

            def __init__(self, num_examples, seed=0):
                rng = torch.Generator()
                rng.manual_seed(seed)
                t = torch.linspace(0, 2 * np.pi, 50)
                # Random amplitude in [1, 5]
                amplitudes = 1 + 4 * torch.rand(num_examples, 1, generator=rng)
                signals = amplitudes * torch.sin(t).unsqueeze(0)
                signals += 0.2 * torch.randn(num_examples, 50, generator=rng)
                self.signals = signals  # (N, 50)
                self.targets = amplitudes  # (N, 1)

            def __len__(self):
                return len(self.signals)

            def __getitem__(self, idx):
                return self.signals[idx], self.targets[idx]

        # ------------------------------------------------------------------
        # DataAdapter: compress each 50-sample signal to [mean, std].
        # ------------------------------------------------------------------
        class SignalAdapter(DataAdapter):

            def adapt_input(self, signal: torch.Tensor, spec) -> torch.Tensor:
                """Return [mean, std] of the signal — shape (2,)."""
                return torch.stack([signal.mean(), signal.std()])

        # ------------------------------------------------------------------
        # Network: takes 2 extracted features, predicts amplitude.
        # ------------------------------------------------------------------
        class SignalNet(NeuralNet):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fc1 = nn.Linear(2, 16)
                self.fc2 = nn.Linear(16, 1)
                self.initialize()

            def forward(self, x):
                x = torch.relu(self.fc1(x))
                return self.fc2(x)

        f_loss = lambda pred, target: (pred - target).pow(2).mean(dim=1)

        torch.manual_seed(0)
        np.random.seed(0)

        dataset_train = RawSignalDataset(2000, seed=0)
        dataset_val = RawSignalDataset(500, seed=1)

        # ------------------------------------------------------------------
        # Mode (a): on-the-fly extraction.
        # The adapter is set on the network; make_data_loader and
        # fit_normalizer_if_needed apply adapt_input automatically.
        # ------------------------------------------------------------------
        print("Mode (a): on-the-fly feature extraction")
        net_a = SignalNet(data_adapter=SignalAdapter(), normalizer="both")
        hist_a = net_a.fit(
            dataset_train,
            f_loss=f_loss,
            optimizer=torch.optim.Adam(net_a.parameters(), lr=1e-3),
            dataset_val=dataset_val,
            num_epochs=30,
            batch_size=64,
        )
        print("  val loss:", net_a.evaluate(dataset_val, 64, f_loss)["loss"])

        # ------------------------------------------------------------------
        # Mode (b): pre-computed extraction with caching.
        # load_or_create_preprocessed_dataset materialises all feature vectors
        # once and saves them to disk.  Subsequent runs load from disk and skip
        # extraction entirely.
        # ------------------------------------------------------------------
        print("Mode (b): pre-computed feature extraction with caching")
        cache_dir = tempfile.mkdtemp(prefix="gsim_adapter_")
        net_b = SignalNet(data_adapter=SignalAdapter(), normalizer="both")

        adapted_train = net_b.load_or_create_preprocessed_dataset(
            dataset_train,
            path=os.path.join(cache_dir, "train_adapted.pk"),
        )
        adapted_val = net_b.load_or_create_preprocessed_dataset(
            dataset_val,
            path=os.path.join(cache_dir, "val_adapted.pk"),
        )

        # The adapted datasets already have preprocessed=True, so the adapter
        # will receive spec.input_already_preprocessed=True.
        hist_b = net_b.fit(
            adapted_train,
            f_loss=f_loss,
            optimizer=torch.optim.Adam(net_b.parameters(), lr=1e-3),
            dataset_val=adapted_val,
            num_epochs=30,
            batch_size=64,
        )
        print("  val loss:", net_b.evaluate(adapted_val, 64, f_loss)["loss"])

        # ------------------------------------------------------------------
        # Mode (b) with callback: the raw dataset is only instantiated if the
        # cached file does not yet exist.
        # ------------------------------------------------------------------
        net_b2 = SignalNet(data_adapter=SignalAdapter(), normalizer="both")
        adapted_train2 = net_b2.load_or_create_preprocessed_dataset(
            lambda: RawSignalDataset(2000, seed=0),  # callback form
            path=os.path.join(cache_dir, "train_adapted.pk"),
        )
        # File already exists from above, so RawSignalDataset is never built.
        assert adapted_train2.preprocessed is True

        # ------------------------------------------------------------------
        # Plot training curves for both modes
        # ------------------------------------------------------------------
        l_G = net_a.plot_training_history(hist_a)
        if l_G:
            l_G[0].l_subplots[0].title = "On-the-fly extraction"

        l_G_b = net_b.plot_training_history(hist_b)
        if l_G_b:
            l_G_b[0].l_subplots[0].title = "Pre-computed extraction"

        return l_G + l_G_b

    # Experiment to illustrate live plotting
    # WIP: improve the network or make the function simpler.
    @staticmethod
    def experiment_1007(l_args):

        class MyDataset(Dataset):

            def __init__(self, num_examples):
                self.num_examples = num_examples
                self.m_feat = 300 + 5 * torch.randn(num_examples, 20)
                self.m_targets = MyDataset.target_fun(
                    self.m_feat) + 100 * torch.randn(num_examples, 1)

            @staticmethod
            def target_fun(m_feat: torch.Tensor) -> torch.Tensor:
                # m_feat is num_examples x 20
                m_feat = (m_feat[:, :10] -
                          300)**2 / 10 + 0.5 * m_feat[:, 10:] + 20
                return torch.sum(m_feat, dim=1, keepdim=True)

            def __len__(self):
                return self.num_examples

            def __getitem__(self, ind):
                return self.m_feat[ind], self.m_targets[ind]

        class MyNet(NeuralNet):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fc1 = nn.Linear(20, 100)
                self.fc2 = nn.Linear(100, 100)
                self.fc3 = nn.Linear(100, 1)
                self.initialize()

            def forward(self, x):
                x = self.fc1(x)
                x = torch.relu(x)
                x = self.fc2(x)
                x = torch.relu(x)
                x = self.fc3(x)
                return x

        torch.manual_seed(0)
        np.random.seed(0)
        import tempfile
        folder = tempfile.mkdtemp(prefix="neural_net_")
        folder = "/tmp/neural_net_live_plot/"

        dataset = MyDataset(500000)

        f_loss = lambda m_pred, m_targets: torch.mean(
            (m_targets - m_pred)**2, dim=1)

        net: NeuralNet = MyNet(normalizer="both", nn_folder=folder)

        # Training
        optimizer = torch.optim.AdamW(net.parameters(),
                                      lr=5e-3,
                                      weight_decay=1e-2)
        lr_scheduler = WarmupCosineMinLRScheduler(
            optimizer,
            warmup_steps=10000,
            total_steps=50000,
            min_lr=1e-4,
        )
        d_training_history = net.fit(dataset,
                                     f_loss=f_loss,
                                     optimizer=optimizer,
                                     lr_scheduler=lr_scheduler,
                                     val_split=0.2,
                                     num_steps=50000,
                                     batch_size=64,
                                     eval_unnormalized_losses=False,
                                     num_steps_eval=2000,
                                     num_steps_report_training_loss=128,
                                     keep_best_val_weights=True,
                                     static_max_hci=0.01,
                                     live_plot=True)

        return net.plot_training_history(d_training_history)

    # Experiment illustrating self-supervised learning via DataAdapter.
    #
    # Scenario: clean 1-D sinusoidal signals are stored without labels.  A
    # DenoisingAdapter synthesises (noisy, clean) training pairs on the fly
    # inside adapt_input, so the raw dataset can be declared no_targets=True
    # and fit() requires no changes.  At inference the adapter skips pair
    # formation and the network denoises user-supplied noisy signals.
    #
    # Key DataAdapter API illustrated:
    #   - adapt_input   : synthesises pairs at training time, identity at inference
    #   - get_no_targets: returns False during training so collate_fn sees
    #                     (inputs, targets); returns True at inference
    @staticmethod
    def experiment_1008(l_args):

        noise_std = 0.5
        signal_len = 50
        n_train = 2000
        n_val = 500

        # ------------------------------------------------------------------
        # Raw dataset: clean sinusoids, NO targets.
        # Each item is a Tensor of shape (signal_len,).
        # ------------------------------------------------------------------
        class CleanSignalDataset(Dataset):

            def __init__(self, n, seed=0):
                rng = torch.Generator()
                rng.manual_seed(seed)
                t = torch.linspace(0, 2 * np.pi, signal_len)
                amplitudes = 1 + 3 * torch.rand(n, generator=rng)
                freqs = 1 + 2 * torch.rand(n, generator=rng)
                self.signals = amplitudes.unsqueeze(1) * torch.sin(
                    freqs.unsqueeze(1) * t.unsqueeze(0))  # (n, signal_len)

            def __len__(self):
                return len(self.signals)

            def __getitem__(self, idx):
                return self.signals[idx]  # plain tensor, no target

        # ------------------------------------------------------------------
        # DenoisingAdapter: synthesises (noisy, clean) pairs at training time.
        # ------------------------------------------------------------------
        class DenoisingAdapter(DataAdapter):

            def adapt_input(self, signal, spec: AdaptationSpec):
                if spec.inference or spec.preprocess_only:
                    # At inference the caller supplies the noisy signal; at
                    # preprocess time we cache clean signals (noise is
                    # stochastic and must not be frozen).
                    return signal
                # Training / evaluation: add noise and form a supervised pair.
                noise = noise_std * torch.randn_like(signal)
                return signal + noise, signal  # (noisy, clean)

            def get_no_targets(self, inner_dataset_has_no_targets, spec):
                # The adapted dataset has targets during training/eval but
                # not at inference or preprocess time.
                if spec.inference or spec.preprocess_only:
                    return True
                return False

        # ------------------------------------------------------------------
        # Network: MLP 50 -> 128 -> 128 -> 50.
        # ------------------------------------------------------------------
        class DenoisingNet(NeuralNet):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fc1 = nn.Linear(signal_len, 128)
                self.fc2 = nn.Linear(128, 128)
                self.fc3 = nn.Linear(128, signal_len)
                self.initialize()

            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = torch.relu(self.fc2(x))
                return self.fc3(x)

        f_loss = lambda pred, clean: (pred - clean).pow(2).mean(dim=1)

        torch.manual_seed(0)
        np.random.seed(0)

        dataset_train = CleanSignalDataset(n_train, seed=0)
        dataset_val = CleanSignalDataset(n_val, seed=1)

        # ------------------------------------------------------------------
        # Training.  fit() is called with no_targets=True because the raw
        # dataset has no labels.  DenoisingAdapter.adapt_input synthesises
        # pairs on the fly; get_no_targets signals this to the pipeline.
        # ------------------------------------------------------------------
        net = DenoisingNet(data_adapter=DenoisingAdapter(), normalizer="both")
        hist = net.fit(
            dataset_train,
            f_loss=f_loss,
            optimizer=torch.optim.Adam(net.parameters(), lr=1e-3),
            dataset_val=dataset_val,
            num_epochs=30,
            batch_size=64,
            no_targets=True,
        )

        # ------------------------------------------------------------------
        # Inference.  Supply noisy signals directly; adapt_input returns them
        # unchanged (spec.inference=True) and the network denoises them.
        # ------------------------------------------------------------------
        rng_inf = torch.Generator()
        rng_inf.manual_seed(42)
        clean_test = dataset_val[0]  # shape (50,)
        noisy_test = clean_test + noise_std * torch.randn(signal_len,
                                                          generator=rng_inf)

        recon = net.predict(noisy_test.unsqueeze(0),
                            output_class=torch.Tensor).squeeze(0)

        mse_noisy = (noisy_test - clean_test).pow(2).mean().item()
        mse_recon = (recon.cpu() - clean_test).pow(2).mean().item()
        print(f"MSE (noisy input vs clean): {mse_noisy:.4f}")
        print(f"MSE (reconstruction vs clean): {mse_recon:.4f}")
        assert mse_recon < mse_noisy, \
            "Reconstruction should be closer to clean than the noisy input."

        # ------------------------------------------------------------------
        # Plots
        # ------------------------------------------------------------------
        l_G = net.plot_training_history(hist)
        if l_G:
            l_G[0].l_subplots[0].title = "Self-supervised denoising — training"

        t = np.linspace(0, 2 * np.pi, signal_len)
        G_signals = GFigure(
            xaxis=t,
            yaxis=clean_test.numpy(),
            legend="clean",
            styles="-",
            xlabel="t",
            ylabel="amplitude",
            title="Denoising: clean / noisy / reconstruction",
        )
        G_signals.add_curve(xaxis=t,
                            yaxis=noisy_test.numpy(),
                            legend="noisy",
                            styles="--")
        G_signals.add_curve(xaxis=t,
                            yaxis=recon.detach().numpy(),
                            legend="reconstruction",
                            styles="-.")

        return l_G + [G_signals]

    # Experiment illustrating training with an IterableDataset (no __len__).
    #
    # Key differences from finite-dataset training:
    #   - num_steps is required (num_epochs cannot be used).
    #   - val_split must be None (default); a separate dataset_val is provided.
    #   - static_max_num_loss_vals bounds each static-metric evaluation pass,
    #     because the training stream has no natural stopping point.
    @staticmethod
    def experiment_1009(l_args):
        """Fit a small MLP to y = sin(2*pi*x) via an infinite data generator.

        The training IterableDataset generates fresh (x, y+noise) pairs on
        every iteration, so there is no epoch and no dataset length. Training
        uses num_steps=3000; validation loss is evaluated on a fixed finite set
        every 300 steps, capped at static_max_num_loss_vals=200 loss values.

        Returns two figures:
            1. Training curves (moving train loss and val loss vs. step).
            2. True function vs. MLP estimate over [-1, 1].
        """
        from torch.utils.data import IterableDataset as _IterableDataset

        def target_fn(x: np.ndarray) -> np.ndarray:
            return np.sin(2 * np.pi * x)

        class SineStream(_IterableDataset):
            """Infinite stream of (x, sin(2*pi*x) + noise) pairs."""

            def __iter__(self):
                rng = np.random.default_rng()
                while True:
                    x = np.float32(rng.uniform(-1.0, 1.0))
                    y = np.float32(target_fn(x) + 0.1 * rng.standard_normal())
                    yield (torch.tensor([x]), torch.tensor([y]))

        class SineDataset(Dataset):
            """Fixed finite validation set."""

            def __init__(self, n: int, seed: int = 0):
                rng = np.random.default_rng(seed)
                x = rng.uniform(-1.0, 1.0, n).astype(np.float32)
                y = (target_fn(x) + 0.1 * rng.standard_normal(n)).astype(
                    np.float32)
                self.x = torch.from_numpy(x[:, None])
                self.y = torch.from_numpy(y[:, None])

            def __len__(self):
                return len(self.x)

            def __getitem__(self, idx):
                return self.x[idx], self.y[idx]

        class MLP(NeuralNet):

            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(1, 64),
                    nn.Tanh(),
                    nn.Linear(64, 64),
                    nn.Tanh(),
                    nn.Linear(64, 1),
                )
                self.initialize()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.net(x)

        torch.manual_seed(0)
        np.random.seed(0)

        dataset_train = SineStream()
        dataset_val = SineDataset(n=200, seed=1)

        net = MLP()
        f_loss = lambda pred, tgt: ((pred - tgt)**2).squeeze(-1)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

        num_steps = 3000
        hist = net.fit(
            dataset_train,
            f_loss=f_loss,
            optimizer=optimizer,
            dataset_val=
            dataset_val,  # val_split must be None (default) for IterableDataset
            num_steps=num_steps,
            batch_size=32,
            num_steps_eval=300,
            num_steps_report_training_loss=150,
            static_max_num_loss_vals=
            200,  # cap each eval pass at 200 loss values
            checkpoint_criterion='never',
            restore_best_checkpoint=False,
        )

        l_G = NeuralNet.plot_training_history(hist, logx=False, logy=True)

        x_plot = np.linspace(-1, 1, 500).astype(np.float32)
        y_true = target_fn(x_plot)
        y_est = net.predict(
            torch.from_numpy(x_plot[:, None]),
            output_class=torch.Tensor,
        ).numpy().ravel()

        G2 = GFigure(
            xlabel="x",
            ylabel="y",
            title="True vs. estimated function (IterableDataset training)",
            xaxis=x_plot,
            yaxis=[y_true, y_est],
            legend=["sin(2πx)", "MLP estimate"],
        )
        return l_G + [G2]

    # Gradient accumulation on the regression task y = A @ x.
    #
    # A single-layer linear perceptron is trained to recover `x_true` from a
    # dataset of small linear systems (y, A) with a random number of rows. Here
    # each example (i.e., each item of the dataset) is a pair (y, A), and it
    # produces a variable number of loss values: one per row of the linear
    # system. The batch size is 2 examples, but the number of loss values per
    # batch is therefore variable. Gradient accumulation is enabled via
    # `min_num_loss_vals_accumulate_grad`, so every optimizer step aggregates
    # enough batches to reach at least that many loss values. The training
    # history is plotted, including the number of loss values used at each step.
    @staticmethod
    def experiment_1010(l_args):

        class LinearSystemDataset(Dataset):
            """Dataset for the regression task y = A @ x_true.

            Each item (example) is a pair (y, A) representing a small linear
            system with a *random* number of rows (equations). Concretely, item
            i is

                A_i:  (m_i, num_params) tensor with m_i drawn at random,
                y_i:  (m_i, 1) tensor equal to A_i @ x_true (+ small noise),

            so that different items contribute a different number of rows, i.e.,
            a different number of loss values. This is precisely the setting in
            which gradient accumulation by number of loss values is interesting:
            the number of loss values per batch is variable.
            """

            def __init__(self,
                         x_true: torch.Tensor,
                         num_items: int = 400,
                         min_rows: int = 1,
                         max_rows: int = 8,
                         noise_std: float = 0.01,
                         seed: int = 0):
                num_params = x_true.numel()
                g = torch.Generator().manual_seed(seed)

                self.l_A = []
                self.l_y = []
                for _ in range(num_items):
                    m = int(
                        torch.randint(min_rows,
                                      max_rows + 1, (1, ),
                                      generator=g).item())
                    A = torch.randn(m, num_params, generator=g)
                    noise = noise_std * torch.randn(m, 1, generator=g)
                    y = A @ x_true.reshape(num_params, 1) + noise
                    self.l_A.append(A)
                    self.l_y.append(y)

            def __len__(self):
                return len(self.l_A)

            def __getitem__(self, idx):
                # Returns the pair (y, A) as requested.
                return self.l_y[idx], self.l_A[idx]

        class LinearPerceptron(NeuralNet):
            """Single-layer linear perceptron with parameters `x`, computing A @ x.

            The collate function is overridden to stack the y's and the A's of the
            items in a batch separately (along their row dimension), producing a single
            larger linear system per batch. It returns the batch as (input, target) =
            (A_batch, y_batch), so that `NeuralNet` feeds A to `forward` and compares
            the output against y.
            """

            def __init__(self, num_params: int, nn_folder=None):
                super().__init__(nn_folder=nn_folder)
                self.linear = nn.Linear(num_params, 1, bias=False)
                self.initialize()

            def forward(self, A: torch.Tensor) -> torch.Tensor:
                return self.linear(A)

            def collate_fn(self, l_batch, no_targets=False):
                # `l_batch` is a list of (y_i, A_i) pairs. Stack the y's and the A's
                # separately into larger tensors with the same number of dimensions.
                l_y = [y for (y, A) in l_batch]
                l_A = [A for (y, A) in l_batch]
                y_batch = torch.cat(l_y, dim=0)  # (sum_i m_i, 1)
                A_batch = torch.cat(l_A, dim=0)  # (sum_i m_i, num_params)
                return A_batch, y_batch  # (input_batch, target_batch)

        def _per_row_mse(output_batch: torch.Tensor,
                         target_batch: torch.Tensor) -> torch.Tensor:
            """Per-row squared error; returns one loss value per row (a vector
            of length equal to the number of rows in the batch)."""
            return ((output_batch - target_batch)**2).squeeze(-1)

        torch.manual_seed(0)

        x_true = torch.tensor([1.5, -2.0, 0.5])
        num_params = x_true.numel()

        dataset = LinearSystemDataset(x_true,
                                      num_items=400,
                                      min_rows=1,
                                      max_rows=8,
                                      noise_std=0.01,
                                      seed=0)

        net = LinearPerceptron(num_params)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.05)

        hist = net.fit(
            dataset,
            f_loss=_per_row_mse,
            optimizer=optimizer,
            num_steps=300,
            batch_size=2,
            shuffle=True,
            min_num_loss_vals_accumulate_grad=40,
            num_steps_report_training_loss=50,
            restore_best_checkpoint=False,
        )

        x_recovered = net.linear.weight.detach().cpu().reshape(-1)
        print("True x       :", x_true.numpy())
        print("Recovered x  :", x_recovered.numpy())
        print("Final train loss (moving estimate):",
              hist.compute_train_loss_me()[-1])

        # In the bottom subfigure, we can see that some training steps have 52
        # or 53 loss values. This may seem wrong, as max_rows = 8. However, the
        # reason is that the batch size is 2. Thus, the maximum number of loss
        # values per training step is 39 + 2 * 8 = 55.
        return NeuralNet.plot_training_history(
            hist, plot_num_loss_vals_per_step=True)

    # Same task as experiment 1010, but each linear system (example) is
    # weighted equally in the loss regardless of its number of rows. To this
    # end, the loss function returns a WeightedLoss object whose weights are
    # 1/m_i for each of the m_i rows of the i-th system in the batch. With
    # these weights, all the loss aggregations performed by NeuralNet
    # (training steps, including gradient accumulation, and static metric
    # evaluations) compute the weighted mean of the loss values, which here
    # equals the average across systems of the per-system mean squared error.
    # A validation dataset is provided so that the validation loss (also a
    # weighted mean) is plotted. At the end, `NeuralNet.evaluate` is invoked on
    # the validation dataset and its result is cross-checked against a manual
    # computation of the weighted validation loss. See `usage.md`, Sec.
    # "Weighted loss values".
    #
    # Unlike in experiment 1010, the systems in a batch are not concatenated
    # into a single large system: the collate function returns a list of A
    # matrices as the input batch and a list of y vectors as the target batch,
    # and `forward` processes the systems in a loop. This is more general (it
    # works even when the examples cannot be concatenated into a tensor) and it
    # lets the loss function obtain the size of each system directly from the
    # targets, so no side information needs to be passed through the batch.
    @staticmethod
    def experiment_1011(l_args):

        class LinearSystemDataset(Dataset):
            """Same dataset as in experiment 1010: each item (example) is a
            pair (y, A) representing a small linear system y = A @ x_true (+
            small noise) with a *random* number of rows."""

            def __init__(self,
                         x_true: torch.Tensor,
                         num_items: int = 400,
                         min_rows: int = 1,
                         max_rows: int = 8,
                         noise_std: float = 0.01,
                         seed: int = 0):
                num_params = x_true.numel()
                g = torch.Generator().manual_seed(seed)

                self.l_A = []
                self.l_y = []
                for _ in range(num_items):
                    m = int(
                        torch.randint(min_rows,
                                      max_rows + 1, (1, ),
                                      generator=g).item())
                    A = torch.randn(m, num_params, generator=g)
                    noise = noise_std * torch.randn(m, 1, generator=g)
                    y = A @ x_true.reshape(num_params, 1) + noise
                    self.l_A.append(A)
                    self.l_y.append(y)

            def __len__(self):
                return len(self.l_A)

            def __getitem__(self, idx):
                return self.l_y[idx], self.l_A[idx]

        class LinearPerceptron(NeuralNet):
            """Same network as in experiment 1010, except that the batches are
            kept as lists: the input batch is a list of A matrices and the
            target batch is a list of y vectors, so `forward` processes the
            systems in a loop instead of a single matrix product."""

            def __init__(self, num_params: int, nn_folder=None):
                super().__init__(nn_folder=nn_folder)
                self.linear = nn.Linear(num_params, 1, bias=False)
                self.initialize()

            def forward(self, l_A: list) -> list:
                # `l_A` is a list of (m_i, num_params) matrices. Returns a list
                # of (m_i, 1) prediction vectors.
                return [self.linear(A) for A in l_A]

            def collate_fn(self, l_batch, no_targets=False):
                # `l_batch` is a list of (y_i, A_i) pairs. Just regroup them
                # into a list of inputs and a list of targets.
                l_y = [y for (y, A) in l_batch]
                l_A = [A for (y, A) in l_batch]
                return l_A, l_y

        def _per_row_weighted_mse(l_output, l_targets) -> WeightedLoss:
            """Per-row squared error with weight 1/m_i for the rows of the i-th
            system, so that each system contributes equally to the loss: the
            weighted mean of the loss values equals the average across systems
            of the per-system mean squared error. The number of rows of each
            system is obtained from the targets themselves."""
            v_vals = torch.cat([((m_pred - y)**2).squeeze(-1)
                                for m_pred, y in zip(l_output, l_targets)])
            v_weights = torch.cat([
                torch.full((y.shape[0], ),
                           1.0 / y.shape[0],
                           device=v_vals.device) for y in l_targets
            ])
            return WeightedLoss(values=v_vals, weights=v_weights)

        torch.manual_seed(0)

        x_true = torch.tensor([1.5, -2.0, 0.5])
        num_params = x_true.numel()

        dataset_train = LinearSystemDataset(x_true,
                                            num_items=400,
                                            min_rows=1,
                                            max_rows=8,
                                            noise_std=0.01,
                                            seed=0)
        dataset_val = LinearSystemDataset(x_true,
                                          num_items=100,
                                          min_rows=1,
                                          max_rows=8,
                                          noise_std=0.01,
                                          seed=1)

        net = LinearPerceptron(num_params)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.05)

        hist = net.fit(
            dataset_train,
            f_loss=_per_row_weighted_mse,
            optimizer=optimizer,
            num_steps=300,
            batch_size=2,
            shuffle=True,
            dataset_val=dataset_val,
            num_steps_eval=50,
            min_num_loss_vals_accumulate_grad=40,
            num_steps_report_training_loss=50,
            restore_best_checkpoint=False,
        )

        # Evaluate the (weighted) validation loss with NeuralNet.evaluate and
        # cross-check it against a manual computation of the average across
        # systems of the per-system mean squared error.
        d_eval = net.evaluate(dataset_val,
                              batch_size=2,
                              f_loss=_per_row_weighted_mse)

        net.eval()
        with torch.no_grad():
            l_per_system_mse = []
            for ind_item in range(len(dataset_val)):
                y, A = dataset_val[ind_item]
                m_pred = net([A.float().to(net.device_type)])[0].cpu()
                l_per_system_mse.append(torch.mean((m_pred - y)**2).item())
        manual_val_loss = float(np.mean(l_per_system_mse))

        x_recovered = net.linear.weight.detach().cpu().reshape(-1)
        print("True x       :", x_true.numpy())
        print("Recovered x  :", x_recovered.numpy())
        print(f"evaluate: val loss = {d_eval['loss']:.6g} ± "
              f"{d_eval['hci']:.6g}")
        print(f"manual  : val loss = {manual_val_loss:.6g}")
        assert np.isclose(d_eval['loss'], manual_val_loss, rtol=1e-4), \
            "NeuralNet.evaluate does not match the manual weighted loss."

        return NeuralNet.plot_training_history(
            hist, plot_num_loss_vals_per_step=True)
