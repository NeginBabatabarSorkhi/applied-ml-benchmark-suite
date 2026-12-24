"""Versioned semantic contracts for the three original benchmark tables."""

from dataclasses import dataclass
from typing import Literal

from . import DatasetError


@dataclass(frozen=True)
class Column:
    name: str
    kind: Literal[
        "integer", "positive_number", "category", "class_code", "text", "identifier"
    ]
    choices: tuple[str, ...] = ()
    minimum: int | None = None
    maximum: int | None = None
    missing_marker: str | None = None
    observed_range: tuple[int, int] | None = None


@dataclass(frozen=True)
class DatasetSchema:
    dataset_id: str
    task: Literal["regression", "multiclass_classification", "binary_classification"]
    predictors: tuple[Column, ...]
    target: Column
    identifier: Column | None = None
    version: str = "1.0"

    @property
    def columns(self) -> tuple[Column, ...]:
        prefix = (self.identifier,) if self.identifier else ()
        return (*prefix, *self.predictors, self.target)


# Closed vocabularies describe this release. Make and model are open text labels.
_VEHICLE_CLASSES = (
    "COMPACT",
    "FULL-SIZE",
    "MID-SIZE",
    "MINICOMPACT",
    "MINIVAN",
    "PICKUP TRUCK - SMALL",
    "PICKUP TRUCK - STANDARD",
    "SPECIAL PURPOSE VEHICLE",
    "STATION WAGON - MID-SIZE",
    "STATION WAGON - SMALL",
    "SUBCOMPACT",
    "SUV - SMALL",
    "SUV - STANDARD",
    "TWO-SEATER",
    "VAN - CARGO",
    "VAN - PASSENGER",
)
_TRANSMISSIONS = (
    "A4",
    "A5",
    "A6",
    "A7",
    "A8",
    "A9",
    "AM5",
    "AM6",
    "AM7",
    "AS4",
    "AS5",
    "AS6",
    "AS7",
    "AS8",
    "AS9",
    "AV",
    "AV6",
    "AV7",
    "AV8",
    "M5",
    "M6",
    "M7",
)

CO2 = DatasetSchema(
    dataset_id="co2",
    task="regression",
    predictors=(
        Column("MODELYEAR", "integer", minimum=1),
        Column("MAKE", "text"),
        Column("MODEL", "text"),
        Column("VEHICLECLASS", "category", _VEHICLE_CLASSES),
        Column("ENGINESIZE", "positive_number"),
        Column("CYLINDERS", "integer", minimum=1),
        Column("TRANSMISSION", "category", _TRANSMISSIONS),
        Column("FUELTYPE", "category", ("D", "E", "X", "Z")),
        Column("FUELCONSUMPTION_CITY", "positive_number"),
        Column("FUELCONSUMPTION_HWY", "positive_number"),
        Column("FUELCONSUMPTION_COMB", "positive_number"),
        Column("FUELCONSUMPTION_COMB_MPG", "integer", minimum=1),
    ),
    target=Column("CO2EMISSIONS", "positive_number"),
)

DRUG = DatasetSchema(
    dataset_id="drug",
    task="multiclass_classification",
    predictors=(
        Column("Age", "integer", minimum=0, observed_range=(15, 74)),
        Column("Sex", "category", ("F", "M")),
        Column("BP", "category", ("HIGH", "LOW", "NORMAL")),
        Column("Cholesterol", "category", ("HIGH", "NORMAL")),
    ),
    target=Column("Drug", "category", ("drugA", "drugB", "drugC", "drugX", "drugY")),
)

CANCER = DatasetSchema(
    dataset_id="cancer",
    task="binary_classification",
    identifier=Column("ID", "identifier"),
    predictors=tuple(
        Column(
            name,
            "integer",
            minimum=1,
            maximum=10,
            missing_marker="?" if name == "BareNuc" else None,
        )
        for name in (
            "Clump",
            "UnifSize",
            "UnifShape",
            "MargAdh",
            "SingEpiSize",
            "BareNuc",
            "BlandChrom",
            "NormNucl",
            "Mit",
        )
    ),
    target=Column("Class", "class_code", ("2", "4")),
)


def get_schema(dataset_id: str) -> DatasetSchema:
    for schema in (CO2, DRUG, CANCER):
        if schema.dataset_id == dataset_id:
            return schema
    raise DatasetError("No validation schema for this dataset.")
