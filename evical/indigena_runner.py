"""Run INDIGENA's own code unchanged (protocol P12). Execute with the INDIGENA checkout as working directory:

python <this file> project            # INDIGENA's OWL2Vec* projection of data/upheno.owl -> data/upheno_owl2vecstar_edges.tsv
python <this file> train [--smoke]    # kge_transd.py with the published inductive Graph-4 setting
The only additions: Weights & Biases is disabled, and INDIGENA's evaluate_model is wrapped so that its final test call
(after the best checkpoint is loaded) also saves the entity embeddings and the entity index for our scoring.
--smoke caps training at 10 epochs (one validation round) to test the installation; it is never used for results.
A wall-clock budget (P12_BUDGET_H, default 8 h) makes INDIGENA's early stopper stop at its next check once exceeded,
so a 12-hour session cannot be lost; the best checkpoint so far is then used and the log says so.
"""
import json
import os
import sys
import time

T0 = time.time()

os.environ.setdefault("WANDB_MODE", "disabled")
sys.path.insert(0, os.getcwd())
ARGS = ["--fold", "0", "--mode", "inductive", "--graph4", "--embedding_dim", "400", "--batch_size", "8192",
        "--learning_rate", "0.001", "--random_seed", "0", "--no_sweep", "--description", "p12"]


def project():
    import kge_transd                                   # starts the JVM exactly as INDIGENA does (mowl.init_jvm("10g"))
    from mowl.datasets import PathDataset
    edges_file, projector = kge_transd.projector_resolver("owl2vecstar")
    if not os.path.exists(edges_file):                  # the same lines as kge_transd.main
        ds = PathDataset("data/upheno.owl")
        train_edges = projector.project(ds.ontology)
        with open(edges_file, "w") as f:
            for edge in train_edges:
                f.write(f"{edge.src}\t{edge.rel}\t{edge.dst}\n")
    print("edges:", sum(1 for _ in open(edges_file)))


def train(smoke=False):
    import numpy as np
    import evaluation
    original = evaluation.evaluate_model

    def wrapped(model, test_disease_genes, gene2pheno, disease2pheno, eval_genes, triples_factory, mode, graph3, graph4,
                output_file_prefix=None, verbose=False):
        if output_file_prefix and os.path.basename(output_file_prefix).startswith("kge_results"):
            import torch as th
            ids = th.tensor(list(triples_factory.entity_to_id.values()))
            emb = model.entity_representations[0](indices=ids.to(next(model.parameters()).device)).cpu().detach().numpy()
            full = np.zeros((len(triples_factory.entity_to_id), emb.shape[1]), np.float32)
            full[ids.numpy()] = emb
            os.makedirs("data/results", exist_ok=True)
            np.save("data/results/INDIGENA_EMB.npy", full)
            json.dump(dict(triples_factory.entity_to_id), open("data/results/INDIGENA_ENTITY_TO_ID.json", "w"))
            print("saved INDIGENA embeddings", full.shape)
        return original(model, test_disease_genes, gene2pheno, disease2pheno, eval_genes, triples_factory, mode,
                        graph3, graph4, output_file_prefix=output_file_prefix, verbose=verbose)
    evaluation.evaluate_model = wrapped                 # before kge_transd / pykeen_utils import it by name
    if smoke:
        from pykeen.training import SLCWATrainingLoop
        orig_train = SLCWATrainingLoop.train

        def capped(self, *a, **k):
            k["num_epochs"] = 10
            return orig_train(self, *a, **k)
        SLCWATrainingLoop.train = capped
    import pykeen_utils
    budget = float(os.environ.get("P12_BUDGET_H", "8")) * 3600
    orig_stop = pykeen_utils.ValidationStopper.should_stop

    def should_stop(self, epoch):
        if time.time() - T0 > budget:
            print(f"P12 TIME BUDGET reached at epoch {epoch} ({budget / 3600:.1f} h): stopping with the best checkpoint so far")
            return True
        return orig_stop(self, epoch)
    pykeen_utils.ValidationStopper.should_stop = should_stop
    import kge_transd
    kge_transd.main.main(args=ARGS, standalone_mode=False)


if __name__ == "__main__":
    if sys.argv[1] == "project":
        project()
    elif sys.argv[1] == "train":
        train(smoke="--smoke" in sys.argv)
    else:
        raise SystemExit("usage: project | train [--smoke]")
