"""Domain classes from the UML class diagram (encapsulated, validated attributes)."""

# Valid ranges from the design brief
CALL_DROPS_RANGE = (0, 500)     # dropped calls per month
TENURE_RANGE = (0, 600)         # months with the operator
COMPLAINTS_RANGE = (0, 50)      # complaints in the last 3 months
VALID_LABELS = {"C", "S"}


def _check_range(name, value, low, high):
    """Return value as a number, or raise ValueError if it is invalid."""
    if value is None:
        return None                       # missing is allowed here; imputed later
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    if value != value:                    # NaN check
        return None
    if value < low or value > high:
        raise ValueError(f"{name}={value} outside valid range {low}-{high}")
    return value


class UsageRecord:
    """Monthly network-usage reading for one subscriber."""

    def __init__(self, call_drops, tenure_months):
        self.call_drops = call_drops
        self.tenure_months = tenure_months

    @property
    def call_drops(self):
        return self.__call_drops

    @call_drops.setter
    def call_drops(self, value):
        self.__call_drops = _check_range("call_drops", value, *CALL_DROPS_RANGE)

    @property
    def tenure_months(self):
        return self.__tenure_months

    @tenure_months.setter
    def tenure_months(self, value):
        self.__tenure_months = _check_range("tenure_months", value, *TENURE_RANGE)


class ComplaintRecord:
    """Complaints logged by one subscriber in the last 3 months."""

    def __init__(self, complaints):
        self.complaints = complaints

    @property
    def complaints(self):
        return self.__complaints

    @complaints.setter
    def complaints(self, value):
        self.__complaints = _check_range("complaints", value, *COMPLAINTS_RANGE)


class Subscriber:
    """A subscriber aggregates one UsageRecord and one ComplaintRecord."""

    def __init__(self, subscriber_id, usage, complaint, label=None):
        if not subscriber_id or not str(subscriber_id).strip():
            raise ValueError("subscriber_id must not be empty")
        self.__subscriber_id = str(subscriber_id).strip()
        self.__usage = usage
        self.__complaint = complaint
        self.label = label

    @property
    def subscriber_id(self):          # read-only: an ID never changes
        return self.__subscriber_id

    @property
    def usage(self):
        return self.__usage

    @property
    def complaint(self):
        return self.__complaint

    @property
    def label(self):
        return self.__label

    @label.setter
    def label(self, value):
        if value is not None and value not in VALID_LABELS:
            raise ValueError(f"label must be 'C' or 'S', got {value!r}")
        self.__label = value

    def to_dict(self):
        return {"id": self.subscriber_id,
                "call_drops": self.usage.call_drops,
                "tenure_months": self.usage.tenure_months,
                "complaints": self.complaint.complaints,
                "label": self.label}

    def __repr__(self):
        return f"Subscriber({self.to_dict()})"
