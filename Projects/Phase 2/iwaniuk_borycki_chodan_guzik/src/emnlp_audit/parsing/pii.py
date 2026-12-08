"""Removal of personal data from evaluator inputs (see proposal, Data Statement).

Redacted: ordinary addresses (``name@host.tld``) and grouped addresses as printed in paper headers
(``{alice,bob}@host.tld``, ``{alice, bob}@host.tld``, ``(alice|bob)@host.tld``).
"""

import re

GROUPED_EMAIL_PATTERN = re.compile(r"[\{\(\[][^\{\}\(\)\[\]@\n]{1,300}[\}\)\]]\s*@\s*[\w\.-]+\.\w+")
EMAIL_PATTERN = re.compile(r"[\w\.\+-]+@[\w\.-]+\.\w+")


def redact_emails(text: str) -> str:
    text = GROUPED_EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)
    return EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)
