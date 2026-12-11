"""核对 Hermes 原生系统提示及其私有运行目录。 / Fingerprint the unmodified Hermes prompt and its sandbox paths."""

from hashlib import sha256
import re


def system_prompt_hashes(text: str) -> dict:
    """只归一化 Hermes 自报的同一个临时 HOME。 / Normalize only Hermes' own, corroborated temporary home."""
    raw = sha256(text.encode("utf-8")).hexdigest()
    normalized = text
    close = "<!-- End Hermes runtime environment -->"
    leading, ending, suffix = text.partition(close)
    prefix, marker, runtime = leading.rpartition("\n# Hermes runtime environment\n")
    if marker and ending and close not in suffix:
        homes = re.findall(r"^User home directory: (/tmp/tmp[a-z0-9_]{8})$", runtime, re.MULTILINE)
        if len(homes) == 1:
            home = homes[0]
            cwd = f"Current working directory: {home}\n"
            scratch = f"Scratch directory: {home}/hermes/cache/scratch "
            if runtime.count("\n" + cwd) == 1 and runtime.count("\n" + scratch) == 1:
                runtime = runtime.replace(
                    f"\nUser home directory: {home}\n", "\nUser home directory: <PRIVATE_HOME>\n"
                )
                runtime = runtime.replace("\n" + cwd, "\nCurrent working directory: <PRIVATE_HOME>\n")
                runtime = runtime.replace(
                    "\n" + scratch, "\nScratch directory: <PRIVATE_HOME>/hermes/cache/scratch "
                )
                # 只处理最后一个运行时 profile 声明，保留域政策内相同的目录文本。 / Keep policy literals intact.
                intro, label, profile = prefix.rpartition("\nActive Hermes profile: ")
                if label and "\nConversation started: " in profile:
                    first, newline, rest = profile.partition("\n")
                    literal = f"Other profiles (if any) live under {home}/hermes/profiles/<name>/."
                    first = first.replace(
                        literal,
                        "Other profiles (if any) live under <PRIVATE_HOME>/hermes/profiles/<name>/.",
                    )
                    prefix = intro + label + first + newline + rest
                normalized = prefix + marker + runtime + ending + suffix
    return {"raw_sha256": raw, "normalized_sha256": sha256(normalized.encode("utf-8")).hexdigest()}
