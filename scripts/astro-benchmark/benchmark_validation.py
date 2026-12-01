"""Comparisons of provider-neutral scientific outputs, outside measured calls."""

import math


SPECIAL_VALUES = {"NaN", "+Infinity", "-Infinity", "-0"}
REQUIRED_FIELDS = {
    "photometry.sap": {"flux", "fluxError", "centroidCol", "centroidRow"},
    "photometry.prf": {"flux"},
    "correctors.pld": {"flux", "fluxError"},
    "correctors.sff": {"flux", "fluxError"},
    "correctors.cbv": {"flux", "fluxError"},
    "lightcurve.flatten": {"flux", "fluxError", "trend"},
    "lightcurve.fold": {"time", "originalTime", "flux", "fluxError", "sourceIndices", "period", "epoch"},
    "lightcurve.outliers": {"mask"},
    "periodogram.bls": {"period", "power", "transitTime", "duration"},
    "periodogram.lomb-scargle": {"period", "power"},
}

# Deterministic cases default to zero-tolerance bitwise ("exact") equality.
# Only solver/FFT/spline-backed cases with documented backend precision differences
# or upstream API asymmetries declare explicit per-field tolerances or optional fields.
CASE_VALIDATION_POLICIES = {
    "prf-kepler-powell8": {
        "mode": "tolerance",
        "fieldTolerances": {
            "flux": {"rtol": 1e-6, "atol": 1e-2},
            "fluxError": {"rtol": 1e-5, "atol": 1e-2},
        },
        "optionalFields": ["fluxError"],
        "reason": (
            "FITPACK bicubic spline / libm log differences perturb Powell's line search "
            "(measured max rel ~4.2e-8 in flux); native Lightkurve TPFModel.fit omits fluxError."
        ),
    },
    "flatten-tess-window101": {
        "mode": "tolerance",
        "fieldTolerances": {
            "flux": {"rtol": 1e-11, "atol": 1e-12},
            "fluxError": {"rtol": 1e-11, "atol": 1e-12},
            "trend": {"rtol": 1e-11, "atol": 1e-12},
        },
        "reason": (
            "Clipping masks, segment cuts, anchors, interpolation, and division match identically; "
            "residual differences (~1.5e-13 rel) come from SciPy LAPACK dgelsd Savitzky-Golay coefficients "
            "and NI_Correlate1D / NumPy reduction order."
        ),
    },
    "flatten-tess-window301": {
        "mode": "tolerance",
        "fieldTolerances": {
            "flux": {"rtol": 1e-10, "atol": 1e-12},
            "fluxError": {"rtol": 1e-10, "atol": 1e-12},
            "trend": {"rtol": 1e-10, "atol": 1e-12},
        },
        "reason": (
            "Clipping masks, segment cuts, anchors, interpolation, and division match identically; "
            "residual differences (~2.2e-12 rel) are dominated by SciPy's unscaled Vandermonde dgelsd "
            "Savitzky-Golay solve, which has larger coefficient error than TypeScript's scaled solver."
        ),
    },
    "lomb-scargle-tess-grid1024": {
        "mode": "tolerance",
        "fieldTolerances": {
            "power": {"rtol": 1e-12, "atol": 1e-13},
        },
        "reason": (
            "Trial period grid is exact; residual power differences (~1.1e-14 rel, max abs ~5.3e-15) "
            "come from NumPy PocketFFT / BLAS / libm trigonometric moment construction in Astropy 8 LRA NUFFT."
        ),
    },
}


def _validate_nonnegative_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite number >= 0.")
    return float(value)


def normalize_validation_policy(raw_policy):
    """Validate and normalize a case validation policy dictionary."""
    if raw_policy is None:
        return {"mode": "exact", "fieldTolerances": {}, "optionalFields": []}
    if not isinstance(raw_policy, dict):
        raise ValueError("Case validation policy must be an object.")
    mode = raw_policy.get("mode", "exact")
    if mode not in {"exact", "tolerance"}:
        raise ValueError(f"Unsupported validation policy mode: {mode!r}.")
    raw_tolerances = raw_policy.get("fieldTolerances", {})
    if not isinstance(raw_tolerances, dict):
        raise ValueError("validation.fieldTolerances must be an object.")
    field_tolerances = {}
    for field, spec in raw_tolerances.items():
        if not isinstance(field, str) or not field:
            raise ValueError("validation.fieldTolerances keys must be nonempty field names.")
        if not isinstance(spec, dict):
            raise ValueError(f"validation.fieldTolerances.{field} must be an object.")
        rtol = _validate_nonnegative_number(spec.get("rtol", 0.0), f"validation.fieldTolerances.{field}.rtol")
        atol = _validate_nonnegative_number(spec.get("atol", 0.0), f"validation.fieldTolerances.{field}.atol")
        field_tolerances[field] = {"rtol": rtol, "atol": atol}
    raw_optional = raw_policy.get("optionalFields", [])
    if not isinstance(raw_optional, list) or any(not isinstance(item, str) or not item for item in raw_optional):
        raise ValueError("validation.optionalFields must be an array of nonempty field names.")
    optional_fields = sorted(set(raw_optional))
    if mode == "exact" and (field_tolerances or optional_fields):
        raise ValueError("Exact validation policy cannot declare fieldTolerances or optionalFields.")
    policy = {"mode": mode, "fieldTolerances": field_tolerances, "optionalFields": optional_fields}
    if "reason" in raw_policy:
        if not isinstance(raw_policy["reason"], str) or not raw_policy["reason"]:
            raise ValueError("validation.reason must be a nonempty string.")
        policy["reason"] = raw_policy["reason"]
    return policy


def resolve_case_policy(case, strict_exact=False):
    if strict_exact:
        return {"mode": "exact", "fieldTolerances": {}, "optionalFields": []}
    if "validation" in case:
        return normalize_validation_policy(case["validation"])
    return normalize_validation_policy(CASE_VALIDATION_POLICIES.get(case["id"]))


def validation_fields(result, operation):
    if result["status"] != "ok":
        raise ValueError(f"Provider status is {result['status']}: {result.get('error', result.get('reason', ''))}")
    if result.get("validationError"):
        raise ValueError(result["validationError"])
    payload = result.get("validationOutput")
    if not isinstance(payload, dict) or payload.get("schemaVersion") != 1:
        raise ValueError("Missing/invalid validationOutput.schemaVersion; expected 1.")
    fields = payload.get("fields")
    if not isinstance(fields, dict) or not fields:
        raise ValueError("Missing/nonempty validationOutput.fields object required.")
    required = REQUIRED_FIELDS.get(operation)
    if required is None:
        raise ValueError(f"No scientific output contract for {operation}.")
    missing = required - fields.keys()
    if missing:
        raise ValueError(f"Missing required validationOutput.fields: {', '.join(sorted(missing))}.")
    for name, values in fields.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"validationOutput.fields.{name} must be a nonempty array.")
        for index, value in enumerate(values):
            numeric = type(value) in (int, float) and math.isfinite(value)
            special = isinstance(value, str) and value in SPECIAL_VALUES
            if not numeric and not special:
                raise ValueError(f"Invalid validationOutput.fields.{name}[{index}]; use numeric values or special-value tokens.")
    return fields


def exact_value(reference, actual):
    # JSON integers/floats represent the same numeric result; storage dtype is excluded.
    if isinstance(reference, str) or isinstance(actual, str):
        return type(reference) is type(actual) and reference == actual
    return reference == actual and (reference != 0 or math.copysign(1, reference) == math.copysign(1, actual))


def _numeric_value(value):
    if value == "-0":
        return 0.0
    if isinstance(value, str):
        return None
    return float(value)


def within_tolerance_value(reference, actual, rtol, atol):
    if exact_value(reference, actual):
        return True, 0.0, 0.0
    ref_num = _numeric_value(reference)
    act_num = _numeric_value(actual)
    if ref_num is None or act_num is None:
        return False, None, None
    abs_diff = abs(ref_num - act_num)
    scale = max(abs(ref_num), abs(act_num))
    rel_diff = abs_diff / scale if scale > 0 else (0.0 if abs_diff == 0 else math.inf)
    return abs_diff <= atol + rtol * scale, abs_diff, rel_diff


def compare_fields_with_policy(reference, actual, policy=None):
    """Compare fields under a normalized policy.

    Returns (differences, tolerated_fields, skipped_optional_fields):
      - differences: fields failing exact or configured tolerance checks (causes mismatch).
      - tolerated_fields: fields with non-zero diffs that satisfied configured tolerances.
      - skipped_optional_fields: allowlisted fields present on only one side.
    """
    resolved = normalize_validation_policy(policy)
    tolerances = resolved["fieldTolerances"]
    optional = set(resolved["optionalFields"])
    differences = []
    tolerated_fields = []
    skipped_optional_fields = []
    for name in sorted(reference.keys() | actual.keys()):
        expected, received = reference.get(name), actual.get(name)
        path = f"validationOutput.fields.{name}"
        if expected is None or received is None:
            missing_from = "reference" if expected is None else "provider"
            if name in optional:
                skipped_optional_fields.append({"field": path, "missingFrom": missing_from})
            else:
                differences.append({"field": path, "kind": "missing-field", "missingFrom": missing_from})
            continue
        tolerance = tolerances.get(name) if resolved["mode"] == "tolerance" else None
        shared = min(len(expected), len(received))
        length_mismatch = len(expected) != len(received)
        if tolerance is None:
            differing = [i for i in range(shared) if not exact_value(expected[i], received[i])]
            mismatch_count = len(differing) + abs(len(expected) - len(received))
            if mismatch_count:
                index = differing[0] if differing else shared
                differences.append({"field": path, "kind": "length" if length_mismatch else "value",
                                    "referenceLength": len(expected), "actualLength": len(received),
                                    "mismatchCount": mismatch_count,
                                    "firstMismatch": {"index": index,
                                                      "referenceValue": expected[index] if index < len(expected) else "<missing>",
                                                      "actualValue": received[index] if index < len(received) else "<missing>"}})
            continue
        rtol, atol = tolerance["rtol"], tolerance["atol"]
        exact_diff_count = 0
        exceeded = []
        max_abs = 0.0
        max_rel = 0.0
        has_finite_diff = False
        nonfinite_mismatch = False
        for i in range(shared):
            if exact_value(expected[i], received[i]):
                continue
            exact_diff_count += 1
            ok, abs_diff, rel_diff = within_tolerance_value(expected[i], received[i], rtol, atol)
            if abs_diff is None:
                nonfinite_mismatch = True
            else:
                has_finite_diff = True
                if abs_diff > max_abs:
                    max_abs = abs_diff
                if rel_diff is not None and math.isfinite(rel_diff) and rel_diff > max_rel:
                    max_rel = rel_diff
            if not ok:
                exceeded.append(i)
        mismatch_count = len(exceeded) + abs(len(expected) - len(received))
        if mismatch_count:
            index = exceeded[0] if exceeded else shared
            entry = {
                "field": path,
                "kind": "length" if length_mismatch else "value",
                "referenceLength": len(expected),
                "actualLength": len(received),
                "mismatchCount": mismatch_count,
                "tolerance": {"rtol": rtol, "atol": atol},
                "firstMismatch": {
                    "index": index,
                    "referenceValue": expected[index] if index < len(expected) else "<missing>",
                    "actualValue": received[index] if index < len(received) else "<missing>",
                },
            }
            if has_finite_diff:
                entry["maxAbsDiff"] = max_abs
                entry["maxRelDiff"] = max_rel
            if nonfinite_mismatch:
                entry["nonfiniteMismatch"] = True
            differences.append(entry)
        elif exact_diff_count:
            tolerated_fields.append({"field": path, "length": shared,
                                     "differingCount": exact_diff_count,
                                     "maxAbsDiff": max_abs, "maxRelDiff": max_rel,
                                     "tolerance": {"rtol": rtol, "atol": atol}})
    return differences, tolerated_fields, skipped_optional_fields


def compare_fields(reference, actual):
    """Zero-tolerance exact field comparison (backward-compatible helper)."""
    differences, _, _ = compare_fields_with_policy(reference, actual, policy=None)
    return differences


def validate_case_outputs(case, results, reference_id, strict_exact=False):
    """Annotate each timing result; return one case receipt without duplicating arrays."""
    policy = resolve_case_policy(case, strict_exact=strict_exact)
    reference = next(result for result in results if result["provider"]["id"] == reference_id)
    summary = {"caseId": case["id"], "referenceProviderId": reference_id,
               "referenceVersion": reference["provider"]["version"],
               "policy": policy, "comparisons": []}
    try:
        expected = validation_fields(reference, case["operation"])
        reference["validation"] = {"status": "reference", "referenceProviderId": reference_id}
        reference_error = None
    except ValueError as error:
        expected, reference_error = None, str(error)
        reference["validation"] = {"status": "unavailable", "reason": reference_error, "referenceProviderId": reference_id}
    for result in results:
        if result is reference:
            continue
        comparison = {"providerId": result["provider"]["id"], "version": result["provider"]["version"],
                      "referenceProviderId": reference_id, "referenceVersion": summary["referenceVersion"],
                      "policyMode": policy["mode"]}
        try:
            actual = validation_fields(result, case["operation"])
            if reference_error:
                raise ValueError(f"Reference {reference_id} unavailable: {reference_error}")
            differences, tolerated, skipped = compare_fields_with_policy(expected, actual, policy=policy)
            if differences:
                status = "mismatch"
            elif tolerated or skipped:
                status = "within-tolerance"
            else:
                status = "exact"
            comparison.update(status=status, differences=differences)
            if tolerated:
                comparison["toleratedFields"] = tolerated
            if skipped:
                comparison["skippedOptionalFields"] = skipped
        except ValueError as error:
            comparison.update(status="unavailable", reason=str(error))
        result["validation"] = comparison
        summary["comparisons"].append(comparison)
    statuses = {comparison["status"] for comparison in summary["comparisons"]}
    if "mismatch" in statuses:
        summary["status"] = "mismatch"
    elif reference_error or "unavailable" in statuses:
        summary["status"] = "unavailable"
    elif "within-tolerance" in statuses:
        summary["status"] = "within-tolerance"
    else:
        summary["status"] = "exact" if statuses else "not-compared"
    if reference_error:
        summary["reason"] = reference_error
    elif not statuses:
        summary["reason"] = "Only one provider selected; cross-version equality was not checked."
    return summary
