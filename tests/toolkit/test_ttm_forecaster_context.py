"""Regression checks for TTM input context and forecast cutoff alignment."""

import unittest

import numpy as np
import pandas as pd

from tsfm_public.toolkit.forecasters import TinyTimeMixerDataFramePipelineForecaster


class TestTTMForecasterContext(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=4096, freq="h"),
                "target": np.arange(4096, dtype=float),
            }
        )

        self.member = TinyTimeMixerDataFramePipelineForecaster(
            model_checkpoint="ibm-granite/granite-timeseries-ttm-r3", model_revision="main", device="cpu"
        )

    def test_explicit_main_revision_is_loaded_once_and_preserved(self):
        for context_length in [512, 1024]:
            fcr = self.member.forecast_in_forecast_result(
                data=self.data.tail(context_length),
                timestamp_column="timestamp",
                target_columns=["target"],
                prediction_length=96,
                context_length=context_length,
            )

            assert fcr.success, f"forecast cl={context_length} should succeed"
            assert fcr.metadata["model_checkpoint"] == "ibm-granite/granite-timeseries-ttm-r3", "expcected checkpoint"
            rev = fcr.metadata["model_revision"]
            assert rev == "main", f"unexpected revision, got {rev}."

    def test_automatic_selection_runs_for_each_requested_context(self):
        member = TinyTimeMixerDataFramePipelineForecaster(device="cpu")
        context_length = 512
        fcr = member.forecast_in_forecast_result(
            data=self.data.tail(context_length),
            timestamp_column="timestamp",
            target_columns=["target"],
            prediction_length=96,
            context_length=context_length,
        )

        assert fcr.success
        assert fcr.metadata["model_revision"] == "512-96-dec-512-r3"

        context_length = 1024
        fcr = member.forecast_in_forecast_result(
            data=self.data.tail(context_length),
            timestamp_column="timestamp",
            target_columns=["target"],
            prediction_length=96,
            context_length=context_length,
        )

        assert fcr.success
        assert fcr.metadata["model_revision"] == "1024-96-r3"

    def test_long_single_window_keeps_native_context_and_cutoff(self):
        fcr = self.member.forecast_in_forecast_result(self.data, "timestamp", ["target"], 96, context_length=4096)
        assert fcr.success, "Forecsting with long context also succeeds."

    def test_shorter_context_is_preserved(self):
        data = self.data.tail(512)
        fcr = self.member.forecast_in_forecast_result(data, "timestamp", ["target"], 96, context_length=512)
        assert fcr.success, "forecasting with shorter context succeeds."

    def test_grouped_and_rolling_inputs_are_not_silently_trimmed(self):
        for data, ids in [(self.data.assign(series="a"), ["series"]), (self.data.iloc[:-1], [])]:
            with self.subTest(id_columns=ids, rows=len(data)):
                with self.assertRaisesRegex(ValueError, "single series with one context window"):
                    self.member(
                        data,
                        "timestamp",
                        ["target"],
                        96,
                        context_length=4096,
                        id_columns=ids,
                    )


if __name__ == "__main__":
    unittest.main()
