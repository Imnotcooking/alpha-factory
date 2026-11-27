"""Versioned designs for combinations of approved single-factor configurations."""

from dataclasses import asdict, dataclass
import hashlib
import json

from showcase.synthetic import DISCLOSURE

from .study import Config, PROJECT


@dataclass(frozen=True)
class FeatureSet:
    configs: tuple[Config, ...]
    lag: int = 0
    scale: str = "Percentile rank"
    winsor: bool = False
    sector_neutral: bool = False

    def __post_init__(self):
        keys = tuple(config.factor for config in self.configs)
        if not 1 <= len(keys) <= 10 or len(set(keys)) != len(keys):
            raise ValueError("Choose one configuration per factor.")
        if type(self.lag) is not int or self.lag not in (0, 1, 5):
            raise ValueError("Feature-set lag must be 0, 1 or 5 sessions.")
        if self.scale not in ("Raw", "Percentile rank", "Z-score"):
            raise ValueError("Unrecognised feature-set scaling.")
        if type(self.winsor) is not bool or type(self.sector_neutral) is not bool:
            raise ValueError("Invalid feature-set transformation flags.")
        object.__setattr__(self, "configs", tuple(sorted(self.configs, key=lambda c: c.factor)))

    def export(self, dataset):
        body = {"schema": "alpha-factory.simulated-feature-set.v1", "status": "SIMULATED",
                "disclosure": DISCLOSURE, "project": PROJECT, "data_sha256": dataset,
                "configs": [asdict(c) for c in self.configs],
                "transform": {"lag": self.lag, "scale": self.scale, "winsor": self.winsor,
                              "sector_neutral": self.sector_neutral}}
        body["feature_set_id"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return json.dumps(body, indent=2)

    @classmethod
    def reopen(cls, raw, dataset):
        if len(raw) > 4096:
            raise ValueError("Feature set exceeds 4 KB.")
        def unique(pairs):
            obj = dict(pairs)
            if len(obj) != len(pairs):
                raise ValueError("Duplicate feature-set field.")
            return obj

        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
        if not isinstance(payload, dict) or not isinstance(payload.get("configs"), list):
            raise ValueError("Expected a versioned feature-set design.")
        try:
            design = cls(tuple(Config(**fields) for fields in payload["configs"]), **payload.get("transform", {}))
        except TypeError as error:
            raise ValueError("Invalid feature-set configurations.") from error
        if payload != json.loads(design.export(dataset)):
            raise ValueError("Feature-set schema, dataset, contents or ID could not be verified.")
        return design

    def transform(self, values, sectors):
        """Apply only trailing or same-date operations on the issuer panel."""
        values = values.shift(self.lag)
        if self.winsor:
            values = values.clip(values.quantile(.05, axis=1), values.quantile(.95, axis=1), axis=0)
        if self.sector_neutral:
            if not set(values.columns) <= set(sectors.index) or sectors.reindex(values.columns).isna().any():
                raise ValueError("Sector assignments must cover every issuer.")
            by_issuer = values.T
            values = (by_issuer - by_issuer.groupby(sectors).transform("mean")).T
        if self.scale == "Percentile rank":
            return values.rank(axis=1, pct=True)
        if self.scale == "Z-score":
            spread = values.std(axis=1)
            return values.sub(values.mean(axis=1), axis=0).div(spread.where(spread > 0), axis=0)
        return values
