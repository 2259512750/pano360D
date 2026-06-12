from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from tqdm.auto import tqdm

from .genotype import clone_config, config_key, normalize_config, pretty_config


@dataclass
class Candidate:
    cfg: Mapping
    metrics: Dict[str, float]
    objectives: Tuple[float, ...]
    key: str
    rank: Optional[int] = None
    crowding: float = 0.0
    generation: int = 0
    meta: Dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "cfg": clone_config(self.cfg),
            "metrics": dict(self.metrics),
            "objectives": list(self.objectives),
            "rank": self.rank,
            "crowding": self.crowding,
            "generation": self.generation,
            "meta": dict(self.meta),
        }


def dominates(a: Candidate, b: Candidate) -> bool:
    better_or_equal = True
    strictly_better = False
    for xa, xb in zip(a.objectives, b.objectives):
        if xa > xb:
            better_or_equal = False
            break
        if xa < xb:
            strictly_better = True
    return better_or_equal and strictly_better


class NSGA2Engine:
    def __init__(
        self,
        model_ref,
        evaluate_fn,
        objective_keys: Sequence[str],
        population_size: int = 48,
        generations: int = 50,
        crossover_prob: float = 0.9,
        mutation_prob: float = 0.1,
        tournament_size: int = 2,
        seed: int = 3407,
        keep_initial_extremes: bool = True,
        show_progress: bool = True,
        verbose: bool = True,
    ):
        self.model_ref = model_ref
        self.evaluate_fn = evaluate_fn
        self.objective_keys = list(objective_keys)
        self.population_size = int(population_size)
        self.generations = int(generations)
        self.crossover_prob = float(crossover_prob)
        self.mutation_prob = float(mutation_prob)
        self.tournament_size = int(tournament_size)
        self.keep_initial_extremes = bool(keep_initial_extremes)
        self.show_progress = bool(show_progress)
        self.verbose = bool(verbose)
        self.rng = random.Random(seed)
        self.eval_cache: Dict[str, Dict] = {}
        self.history: List[Candidate] = []

        if self.population_size <= 0:
            raise ValueError(f"population_size must be positive, got {self.population_size}.")
        if self.generations < 0:
            raise ValueError(f"generations must be >= 0, got {self.generations}.")
        if self.tournament_size <= 0:
            raise ValueError(f"tournament_size must be positive, got {self.tournament_size}.")
        if self.tournament_size > self.population_size:
            old = self.tournament_size
            self.tournament_size = self.population_size
            self._log(
                f"[Search] tournament_size={old} is larger than population_size={self.population_size}; "
                f"clamped to {self.tournament_size}."
            )

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def _objectives_from_metrics(self, metrics: Mapping[str, float]) -> Tuple[float, ...]:
        vals = []
        for key in self.objective_keys:
            vals.append(float(metrics[key]))
        return tuple(vals)

    def _new_candidate(self, cfg: Mapping, generation: int = 0, meta: Optional[Dict] = None) -> Candidate:
        cfg = normalize_config(cfg)
        key = config_key(cfg)
        metrics = self.evaluate_fn(cfg, cache=self.eval_cache)
        cand = Candidate(
            cfg=cfg,
            metrics=metrics,
            objectives=self._objectives_from_metrics(metrics),
            key=key,
            generation=int(generation),
            meta=meta or {},
        )
        self.history.append(cand)
        return cand

    def _unique_append(self, dest: List[Candidate], cand: Candidate, seen: set):
        if cand.key not in seen:
            dest.append(cand)
            seen.add(cand.key)
            return True
        return False

    def _blocked_keys_for_offspring(self, population: Optional[Sequence[Candidate]] = None) -> set:
        blocked = set(self.eval_cache.keys())
        if population is not None:
            blocked.update(c.key for c in population)
        return blocked

    def initialize_population(self) -> List[Candidate]:
        population: List[Candidate] = []
        seen = set()

        self._log(f"[Search] Initializing population: target={self.population_size}")
        pbar = tqdm(total=self.population_size, desc="Init population", dynamic_ncols=True, leave=True) if self.show_progress else None

        try:
            if self.keep_initial_extremes:
                for tag, cfg in [("max", self.model_ref.max_config), ("min", self.model_ref.min_config)]:
                    cand = self._new_candidate(cfg, generation=0, meta={"init": tag})
                    if self._unique_append(population, cand, seen):
                        if pbar is not None:
                            pbar.update(1)
                            pbar.set_postfix_str(f"last={tag}")

            while len(population) < self.population_size:
                cfg = self.model_ref.sample_config(mode="random", rng=self.rng)
                cand = self._new_candidate(cfg, generation=0, meta={"init": "random"})
                if self._unique_append(population, cand, seen):
                    if pbar is not None:
                        pbar.update(1)
                        pbar.set_postfix_str(f"uniq={len(population)}")
        finally:
            if pbar is not None:
                pbar.close()

        self._log(f"[Search] Population initialized: {len(population)} candidates")
        return population

    @staticmethod
    def non_dominated_sort(population: Sequence[Candidate]) -> List[List[Candidate]]:
        fronts: List[List[Candidate]] = []
        S = {i: [] for i in range(len(population))}
        n = {i: 0 for i in range(len(population))}
        first_front = []

        for i, p in enumerate(population):
            for j, q in enumerate(population):
                if i == j:
                    continue
                if dominates(p, q):
                    S[i].append(j)
                elif dominates(q, p):
                    n[i] += 1
            if n[i] == 0:
                p.rank = 0
                first_front.append(i)

        current = first_front
        rank = 0
        while current:
            front = [population[i] for i in current]
            fronts.append(front)
            next_front = []
            for i in current:
                for j in S[i]:
                    n[j] -= 1
                    if n[j] == 0:
                        population[j].rank = rank + 1
                        next_front.append(j)
            rank += 1
            current = next_front

        return fronts

    @staticmethod
    def assign_crowding(front: List[Candidate]):
        if not front:
            return
        for c in front:
            c.crowding = 0.0
        if len(front) <= 2:
            for c in front:
                c.crowding = float("inf")
            return

        n_obj = len(front[0].objectives)
        for m in range(n_obj):
            front.sort(key=lambda c: c.objectives[m])
            front[0].crowding = float("inf")
            front[-1].crowding = float("inf")
            f_min = front[0].objectives[m]
            f_max = front[-1].objectives[m]
            if abs(f_max - f_min) < 1e-12:
                continue
            for i in range(1, len(front) - 1):
                prev_v = front[i - 1].objectives[m]
                next_v = front[i + 1].objectives[m]
                front[i].crowding += (next_v - prev_v) / (f_max - f_min)

    def sort_and_rank(self, population: List[Candidate]) -> List[List[Candidate]]:
        fronts = self.non_dominated_sort(population)
        for front in fronts:
            self.assign_crowding(front)
        return fronts

    def tournament(self, population: Sequence[Candidate]) -> Candidate:
        pop_list = list(population)
        if not pop_list:
            raise ValueError("Cannot run tournament selection on an empty population.")
        k = min(self.tournament_size, len(pop_list))
        chosen = self.rng.sample(pop_list, k=k)
        chosen.sort(key=lambda c: (c.rank, -c.crowding))
        return chosen[0]

    def make_offspring(self, population: Sequence[Candidate], generation: int) -> List[Candidate]:
        offspring: List[Candidate] = []
        seen_offspring = set()
        blocked_keys = self._blocked_keys_for_offspring(population)

        self._log(f"[Search] Generating offspring for gen={generation}: target={self.population_size}")
        pbar = tqdm(total=self.population_size, desc=f"Offspring Gen {generation}", dynamic_ncols=True, leave=True) if self.show_progress else None

        try:
            while len(offspring) < self.population_size:
                p1 = self.tournament(population)
                p2 = self.tournament(population)
                if self.rng.random() < self.crossover_prob:
                    child_cfg = self.model_ref.crossover_config(p1.cfg, p2.cfg, rng=self.rng)
                else:
                    donor = p1 if self.rng.random() < 0.5 else p2
                    child_cfg = clone_config(donor.cfg)

                child_cfg = self.model_ref.mutate_config(child_cfg, prob=self.mutation_prob, rng=self.rng)
                child_cfg = normalize_config(child_cfg)
                key = config_key(child_cfg)
                if key in seen_offspring or key in blocked_keys:
                    continue

                cand = self._new_candidate(
                    child_cfg,
                    generation=generation,
                    meta={"parent_a": p1.key, "parent_b": p2.key},
                )
                offspring.append(cand)
                seen_offspring.add(key)
                blocked_keys.add(key)
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix_str(f"uniq={len(offspring)}")
        finally:
            if pbar is not None:
                pbar.close()

        self._log(f"[Search] Offspring generated for gen={generation}: {len(offspring)} candidates")
        return offspring

    def environmental_selection(self, population: Sequence[Candidate], offspring: Sequence[Candidate]) -> List[Candidate]:
        union = list(population) + list(offspring)
        fronts = self.sort_and_rank(union)
        next_population: List[Candidate] = []
        for front in fronts:
            if len(next_population) + len(front) <= self.population_size:
                next_population.extend(front)
            else:
                front.sort(key=lambda c: (-c.crowding, c.rank))
                needed = self.population_size - len(next_population)
                next_population.extend(front[:needed])
                break
        return next_population

    def get_pareto_front(self, population: Sequence[Candidate]) -> List[Candidate]:
        fronts = self.sort_and_rank(list(population))
        pareto = fronts[0] if fronts else []
        pareto = sorted(pareto, key=lambda c: tuple(c.objectives))
        return pareto

    @staticmethod
    def unique_candidates(candidates: Sequence[Candidate]) -> List[Candidate]:
        unique: Dict[str, Candidate] = {}
        for cand in candidates:
            unique[cand.key] = cand
        return list(unique.values())

    def run(self):
        self._log(
            f"[Search] Start NSGA-II | pop={self.population_size} gen={self.generations} "
            f"objectives={self.objective_keys}"
        )

        population = self.initialize_population()
        self.sort_and_rank(population)

        summary = []
        pareto = self.get_pareto_front(population)
        summary.append({"generation": 0, "pareto_size": len(pareto), "best": pareto[0].metrics if pareto else {}})
        if pareto:
            self._log(f"[Search] Generation 000 | Pareto={len(pareto):03d} | Best={pretty_config(pareto[0].cfg)} | Metrics={pareto[0].metrics}")

        for gen in range(1, self.generations + 1):
            self._log(f"[Search] ===== Generation {gen:03d}/{self.generations:03d} =====")
            offspring = self.make_offspring(population, generation=gen)
            self._log(f"[Search] Environmental selection for gen={gen}")
            population = self.environmental_selection(population, offspring)
            pareto = self.get_pareto_front(population)
            summary.append({"generation": gen, "pareto_size": len(pareto), "best": pareto[0].metrics if pareto else {}})
            pretty = pretty_config(pareto[0].cfg) if pareto else "n/a"
            self._log(f"[Search] Generation {gen:03d} | Pareto={len(pareto):03d} | Best={pretty} | Metrics={pareto[0].metrics if pareto else {}}")

        unique_history = self.unique_candidates(self.history)
        global_pareto = self.get_pareto_front(unique_history)

        return {
            "population": [c.to_dict() for c in population],
            "final_pareto": [c.to_dict() for c in pareto],
            "pareto": [c.to_dict() for c in global_pareto],
            "history": [c.to_dict() for c in unique_history],
            "summary": summary,
        }
