from pathlib import Path

import pyarrow as pa
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.filters import SamplerFilter
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.writers import ParquetWriter
from numpy.random import default_rng
from pyarrow.parquet import read_schema


class RankSampler(SamplerFilter):
    def __init__(self, rate, seed):
        super().__init__(rate=rate, seed=seed)
        self.seed = seed

    def run(self, data, rank=0, world_size=1):
        self.uniform = default_rng([self.seed, rank]).uniform
        return super().run(data, rank, world_size)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    source = here.parents[2] / "fineweb-edu/data"
    schema = pa.schema(
        field for field in read_schema(min(source.glob("*/*.parquet"))) if field.name != "date"
    )

    LocalPipelineExecutor(
        tasks=128,
        workers=32,
        pipeline=[
            ParquetReader(str(source), glob_pattern="*/*.parquet"),
            RankSampler(rate=0.4, seed=42),
            ParquetWriter(str(source.parent / "sample-520BT"), expand_metadata=True, schema=schema),
        ],
    ).run()
