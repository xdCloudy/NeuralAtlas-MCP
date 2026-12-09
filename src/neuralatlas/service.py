"""Orchestrates audited model jobs and approval-bound evidence."""

import asyncio
import os
import secrets
import time

from .atlas import Atlas
from .backends import QWEN4_TEXT
from .scheduler import Scheduler
from .schema import ExperimentResult, Plan, Result
from .storage import LocalStore
from .worker import digest


class Service:
    def __init__(self, settings):
        self.settings = settings
        self.store = LocalStore(settings)
        self.scheduler = Scheduler(settings)
        self.graph = None
        if os.environ.get("NEURALATLAS_NEO4J_URI"):
            from .neo4j_store import Neo4jStore

            self.graph = Neo4jStore()
        self.atlas = Atlas(self.store, self.graph)

    def close(self):
        if self.graph:
            self.graph.close()

    async def _job(self, operation, *, model=None, args=None, fingerprint=None, admit=None):
        if model is not None and model not in self.settings.models:
            raise ValueError("Unknown model alias")
        subject = model or "server"
        self.store.audit(f"{operation}:start", subject)
        start = time.perf_counter()
        try:
            result = await self.scheduler.run(
                operation, model=model, args=args, fingerprint=fingerprint, admit=admit
            )
        except asyncio.CancelledError:
            self.store.audit(f"{operation}:cancelled", subject)
            raise
        except ValueError:
            self.store.audit(f"{operation}:failed", subject)
            raise
        self.store.audit(f"{operation}:completed", subject)
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 3)
        return result

    async def hardware(self):
        result = await self._job("hardware")
        return {
            "hardware": result,
            "budgets": self.settings.limits.model_dump(),
            "pending_jobs": self.scheduler.pending,
        }

    async def inspect(self, operation, model, **args):
        data = await self._job(operation, model=model, args=args)
        fingerprint = data.pop("fingerprint")
        payload = data.pop("artifact_payload", None)
        artifact = None
        if payload is not None:
            artifact = self.store.put_artifact(
                operation,
                {
                    "fingerprint": fingerprint,
                    "request_digest": digest(args),
                    "summary": data,
                    "sample": payload,
                },
            )
        return Result(fingerprint=fingerprint, summary=data, artifact=artifact)

    async def plan(self, model, design):
        if any(len(x) > self.settings.limits.tokens for x in design.held_out + design.discovery):
            raise ValueError("Experiment exceeds token limits")
        inspection = await self.inspect("inspect", model)
        if not inspection.summary["activation_candidate"]:
            raise ValueError("This checkpoint is not a candidate for runtime interventions")
        if design.site == "ple":
            declared = inspection.summary.get("text_config", {})
            layers = declared.get("ple_layer_ids")
            if (
                inspection.summary.get("runtime_model_type") != QWEN4_TEXT
                or not isinstance(layers, list)
                or (design.layer + 1 not in layers)
            ):
                raise ValueError("The chosen layer has no per-layer embedding hook")
        payload = {
            "model": model,
            "fingerprint": inspection.fingerprint,
            "experiment": design.model_dump(mode="json"),
        }
        spec = self.settings.models[model]
        payload.update(backend=spec.backend, device=spec.device)
        plan = Plan(id=digest({**payload, "nonce": secrets.token_hex(16)}), **payload)
        self.store.save_plan(plan)
        return plan

    async def run_experiment(self, ident):
        plan = self.store.plan(ident)
        spec = self.settings.models.get(plan.model)
        if spec is None or (spec.backend, spec.device) != (plan.backend, plan.device):
            raise ValueError("The registered runtime profile differs from the approved plan")
        data = await self._job(
            "experiment",
            model=plan.model,
            args={"experiment": plan.experiment.model_dump()},
            fingerprint=plan.fingerprint,
            admit=lambda: self.store.consume(ident),
        )
        fingerprint = data.pop("fingerprint")
        scores = data.pop("artifact_payload")
        artifact = self.store.put_artifact(
            "experiment", {"plan": plan.model_dump(), "result": data, "scores": scores}
        )
        evidence, experiment = self.atlas.commit_experiment(plan, data, artifact, scores)
        return ExperimentResult(
            fingerprint=fingerprint,
            summary=data,
            artifact=artifact,
            evidence_id=evidence,
            experiment_id=experiment,
            verdict=data["verdict"],
        )
