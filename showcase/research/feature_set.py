"""Versioned designs for combinations of approved single-factor configurations."""

from dataclasses import asdict, dataclass
import hashlib
import json

from showcase.synthetic import DISCLOSURE

from .study import Config, PROJECT


@dataclass(frozen=True)
class FeatureSet:
    configs: tuple[Config, ...]

    def __post_init__(self):
        keys = tuple(config.factor for config in self.configs)
        if not 1 <= len(keys) <= 10 or len(set(keys)) != len(keys):
            raise ValueError("Choose one configuration per factor.")
        object.__setattr__(self, "configs", tuple(sorted(self.configs, key=lambda c: c.factor)))

    def export(self, dataset):
        body = {"schema": "alpha-factory.simulated-feature-set.v1", "status": "SIMULATED",
                "disclosure": DISCLOSURE, "project": PROJECT, "data_sha256": dataset,
                "configs": [asdict(c) for c in self.configs]}
        body["feature_set_id"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return json.dumps(body, indent=2)

    @classmethod
    def reopen(cls, raw, dataset):
        if len(raw) > 4096:
            raise ValueError("Feature set exceeds 4 KB.")
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("configs"), list):
            raise ValueError("Expected a versioned feature-set design.")
        try:
            design = cls(tuple(Config(**fields) for fields in payload["configs"]))
        except TypeError as error:
            raise ValueError("Invalid feature-set configurations.") from error
        if raw.decode("utf-8").strip() != design.export(dataset):
            raise ValueError("Feature-set schema, dataset, contents or ID could not be verified.")
        return design
