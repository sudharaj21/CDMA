import os
import json
import time
import copy
import random
import torch
import torch.nn as nn
from typing import List, Dict, Tuple

# Import GPU utility, Supernet, and SynFlow Evaluator from Steps 1–3
from load_bioclip_1 import get_gpu_device, load_and_inflate_bioclip_backbone
from supernet_assembling_2 import RealBioCLIP2MedSAM2Supernet
from synflow_evaluator_3 import SynFlowEvaluator, load_real_calibration_scan


class EvolutionaryNAS:
    """
    Hardware-Aware Genetic Algorithm Engine for optimizing 3D spatial adapter
    placement and dynamic decoder depth on the GTX 1650 Ti (4 GB VRAM).
    Balances synaptic gradient flow (SynFlow) against trainable parameter cost.
    """
    def __init__(
        self,
        evaluator: SynFlowEvaluator,
        num_vit_blocks: int = 12,
        max_decoder_depth: int = 6,
        pop_size: int = 10,
        generations: int = 8,
        mutation_rate: float = 0.25,
        efficiency_exponent: float = 0.35
    ):
        self.evaluator = evaluator
        self.num_vit_blocks = num_vit_blocks
        self.max_decoder_depth = max_decoder_depth
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.efficiency_exponent = efficiency_exponent

        # Precompute exact trainable parameter counts per module for fast fitness penalties
        supernet = self.evaluator.supernet
        self.base_trainable_params = sum(
            p.numel() for p in supernet.visual_backbone.conv1.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in supernet.decoder.in_proj.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in supernet.decoder.up_blocks.parameters() if p.requires_grad
        )
        self.params_per_adapter = sum(
            p.numel() for p in supernet.adapters[0].parameters() if p.requires_grad
        )
        self.params_per_decoder_layer = sum(
            p.numel() for p in supernet.decoder.decoder_layers[0].parameters() if p.requires_grad
        )

    def _estimate_trainable_params(self, chromosome: Dict) -> int:
        """Computes exact trainable parameter count for a candidate sub-network."""
        active_adapters = sum(chromosome["adapter_mask"])
        dec_layers = chromosome["decoder_depth"]
        return (
            self.base_trainable_params
            + active_adapters * self.params_per_adapter
            + dec_layers * self.params_per_decoder_layer
        )

    def _sample_random_chromosome(self) -> Dict:
        """Generates a valid random candidate chromosome (at least 2 active adapters)."""
        mask = [random.choice([0, 1]) for _ in range(self.num_vit_blocks)]
        if sum(mask) < 2:
            for idx in random.sample(range(self.num_vit_blocks), 2):
                mask[idx] = 1
        return {
            "adapter_mask": mask,
            "decoder_depth": random.randint(1, self.max_decoder_depth)
        }

    def _mutate(self, chromosome: Dict) -> Dict:
        """Mutates adapter bitmask and decoder depth while enforcing minimum capacity."""
        mutated = copy.deepcopy(chromosome)
        for i in range(self.num_vit_blocks):
            if random.random() < self.mutation_rate:
                mutated["adapter_mask"][i] = 1 - mutated["adapter_mask"][i]

        if sum(mutated["adapter_mask"]) < 2:
            for idx in random.sample(range(self.num_vit_blocks), 2):
                mutated["adapter_mask"][idx] = 1

        if random.random() < self.mutation_rate:
            delta = random.choice([-1, 1])
            mutated["decoder_depth"] = max(
                1, min(self.max_decoder_depth, mutated["decoder_depth"] + delta)
            )
        return mutated

    def _crossover(self, parent_a: Dict, parent_b: Dict) -> Dict:
        """Single-point crossover combining genetic traits from two parent architectures."""
        pt = random.randint(1, self.num_vit_blocks - 1)
        child_mask = parent_a["adapter_mask"][:pt] + parent_b["adapter_mask"][pt:]
        if sum(child_mask) < 2:
            for idx in random.sample(range(self.num_vit_blocks), 2):
                child_mask[idx] = 1
        child_decoder = random.choice([parent_a["decoder_depth"], parent_b["decoder_depth"]])
        return {"adapter_mask": child_mask, "decoder_depth": child_decoder}

    def search(
        self,
        real_3d_batch: torch.Tensor,
        save_path: str = "./exported_models/nas_search_results.json"
    ) -> Tuple[Dict, float, List[Dict]]:
        """
        Executes the evolutionary search loop on the GTX 1650 Ti using real CT
        scan dimensions and saves the optimal architecture to JSON.
        """
        print(f"\n--- Initializing EA-NAS Population (Size = {self.pop_size}, Generations = {self.generations}) ---")
        population = [self._sample_random_chromosome() for _ in range(self.pop_size)]

        best_chromosome = None
        best_fitness = -float("inf")
        best_raw_synflow = 0.0
        history = []

        search_start = time.perf_counter()

        for gen in range(1, self.generations + 1):
            gen_start = time.perf_counter()
            fitness_scores = []
            raw_synflows = []

            for indiv in population:
                raw_sf = self.evaluator.compute_score(
                    real_3d_batch=real_3d_batch,
                    adapter_mask=indiv["adapter_mask"],
                    decoder_depth=indiv["decoder_depth"]
                )
                trainable_params_m = self._estimate_trainable_params(indiv) / 1e6
                fitness = raw_sf / (trainable_params_m ** self.efficiency_exponent)

                raw_synflows.append(raw_sf)
                fitness_scores.append(fitness)

                if fitness > best_fitness:
                    best_fitness = fitness
                    best_raw_synflow = raw_sf
                    best_chromosome = copy.deepcopy(indiv)

            ranked = sorted(
                zip(fitness_scores, raw_synflows, population),
                key=lambda x: x[0],
                reverse=True
            )
            ranked_pop = [x[2] for x in ranked]
            top_fit, top_sf, top_chrom = ranked[0]
            avg_fit = sum(fitness_scores) / len(fitness_scores)
            top_params_m = self._estimate_trainable_params(top_chrom) / 1e6
            gen_time = time.perf_counter() - gen_start

            print(
                f"Gen [{gen:02d}/{self.generations:02d}] ({gen_time:.2f}s) | "
                f"Best Fitness: {top_fit:.4e} (SynFlow: {top_sf:.4e}) | "
                f"Params: {top_params_m:.2f}M | "
                f"Adapters: {sum(top_chrom['adapter_mask'])}/12 | "
                f"Decoder: {top_chrom['decoder_depth']}/6"
            )

            history.append({
                "generation": gen,
                "best_fitness": top_fit,
                "avg_fitness": avg_fit,
                "best_raw_synflow": top_sf,
                "top_adapter_mask": top_chrom["adapter_mask"],
                "top_decoder_depth": top_chrom["decoder_depth"],
                "top_trainable_params_M": round(top_params_m, 3)
            })

            # Elitism + Tournament Selection + Crossover/Mutation
            new_population = copy.deepcopy(ranked_pop[:2])
            pool_size = max(2, self.pop_size // 2)
            while len(new_population) < self.pop_size:
                parent_a = random.choice(ranked_pop[:pool_size])
                parent_b = random.choice(ranked_pop[:pool_size])
                child = self._mutate(self._crossover(parent_a, parent_b))
                new_population.append(child)

            population = new_population

        total_search_sec = time.perf_counter() - search_start
        best_params_m = self._estimate_trainable_params(best_chromosome) / 1e6

        print("\n" + "=" * 60)
        print("EVOLUTIONARY NAS SEARCH COMPLETE (GTX 1650 Ti)")
        print("=" * 60)
        print(f"Total Search Time        : {total_search_sec:.2f} seconds")
        print(f"Optimal Fitness Score    : {best_fitness:.4e}")
        print(f"Optimal Raw SynFlow      : {best_raw_synflow:.4e}")
        print(f"Optimal Adapter Mask     : {best_chromosome['adapter_mask']} ({sum(best_chromosome['adapter_mask'])}/12 active)")
        print(f"Optimal Decoder Depth    : {best_chromosome['decoder_depth']}/6 layers")
        print(f"Extracted Trainable Size : {best_params_m:.2f}M parameters")
        print("=" * 60)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump({
                "optimal_adapter_mask": best_chromosome["adapter_mask"],
                "optimal_decoder_depth": best_chromosome["decoder_depth"],
                "best_fitness": best_fitness,
                "best_raw_synflow": best_raw_synflow,
                "trainable_params_M": round(best_params_m, 3),
                "search_time_sec": round(total_search_sec, 2),
                "history": history
            }, f, indent=2)
        print(f"Saved optimal NAS architecture -> {save_path}")

        return best_chromosome, best_fitness, history


# ==========================================
# Step 4 Verification on GTX 1650 Ti
# ==========================================
if __name__ == "__main__":
    print("=== STEP 4: Executing Hardware-Aware EA-NAS Loop (GTX 1650 Ti) ===")

    # Reproducibility seed
    random.seed(42)
    torch.manual_seed(42)

    device = get_gpu_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Load BioCLIP, Supernet, and SynFlow Evaluator on GPU
    bioclip_visual = load_and_inflate_bioclip_backbone()
    supernet = RealBioCLIP2MedSAM2Supernet(visual_backbone=bioclip_visual)
    evaluator = SynFlowEvaluator(supernet, device)

    # 2. Load real 3D Spleen CT volume from Task09_Spleen
    real_3d_scan_batch = load_real_calibration_scan(data_dir="./data/Task09_Spleen", device=device)

    # 3. Run Evolutionary NAS (10 candidates x 8 generations = 80 architectures evaluated)
    nas_engine = EvolutionaryNAS(
        evaluator=evaluator,
        num_vit_blocks=12,
        max_decoder_depth=6,
        pop_size=10,
        generations=8,
        mutation_rate=0.25,
        efficiency_exponent=0.35
    )

    best_chrom, best_fit, _ = nas_engine.search(
        real_3d_batch=real_3d_scan_batch,
        save_path="./exported_models/nas_search_results.json"
    )

    vram_used_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"Peak GTX 1650 Ti VRAM Used: {vram_used_mb:.2f} MB / 4096.00 MB")
    print("\nSUCCESS: Step 4 completed on GPU!")