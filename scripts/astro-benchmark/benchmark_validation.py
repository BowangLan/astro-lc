"""Exact comparisons of provider-neutral scientific outputs, outside measured calls."""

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


def compare_fields(reference, actual):
    differences = []
    for name in sorted(reference.keys() | actual.keys()):
        expected, received = reference.get(name), actual.get(name)
        path = f"validationOutput.fields.{name}"
        if expected is None or received is None:
            differences.append({"field": path, "kind": "missing-field",
                                "missingFrom": "reference" if expected is None else "provider"})
            continue
        shared = min(len(expected), len(received))
        differing = [i for i in range(shared) if not exact_value(expected[i], received[i])]
        mismatch_count = len(differing) + abs(len(expected) - len(received))
        if mismatch_count:
            index = differing[0] if differing else shared
            differences.append({"field": path, "kind": "length" if len(expected) != len(received) else "value",
                                "referenceLength": len(expected), "actualLength": len(received),
                                "mismatchCount": mismatch_count,
                                "firstMismatch": {"index": index,
                                                  "referenceValue": expected[index] if index < len(expected) else "<missing>",
                                                  "actualValue": received[index] if index < len(received) else "<missing>"}})
    return differences


def validate_case_outputs(case, results, reference_id):
    """Annotate each timing result; return one case receipt without duplicating arrays."""
    reference = next(result for result in results if result["provider"]["id"] == reference_id)
    summary = {"caseId": case["id"], "referenceProviderId": reference_id,
               "referenceVersion": reference["provider"]["version"], "comparisons": []}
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
                      "referenceProviderId": reference_id, "referenceVersion": summary["referenceVersion"]}
        try:
            actual = validation_fields(result, case["operation"])
            if reference_error:
                raise ValueError(f"Reference {reference_id} unavailable: {reference_error}")
            differences = compare_fields(expected, actual)
            comparison.update(status="mismatch" if differences else "exact", differences=differences)
        except ValueError as error:
            comparison.update(status="unavailable", reason=str(error))
        result["validation"] = comparison
        summary["comparisons"].append(comparison)
    statuses = {comparison["status"] for comparison in summary["comparisons"]}
    if "mismatch" in statuses:
        summary["status"] = "mismatch"
    elif reference_error or "unavailable" in statuses:
        summary["status"] = "unavailable"
    else:
        summary["status"] = "exact" if statuses else "not-compared"
    if reference_error:
        summary["reason"] = reference_error
    elif not statuses:
        summary["reason"] = "Only one provider selected; cross-version equality was not checked."
    return summary
