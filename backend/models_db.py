from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from backend.database import Base


def _utcnow():
    return datetime.now(timezone.utc)


class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)

    # 18 raw model input features (SQL-safe column names)
    age = Column(Integer, nullable=False)
    job = Column(String(64), nullable=False)
    marital = Column(String(32), nullable=False)
    education = Column(String(64), nullable=False)
    default_status = Column(String(32), nullable=False)
    housing = Column(String(32), nullable=False)
    loan = Column(String(32), nullable=False)
    contact = Column(String(32), nullable=False)
    month = Column(String(16), nullable=False)
    day_of_week = Column(String(16), nullable=False)
    pdays = Column(Integer, nullable=False)
    previous = Column(Integer, nullable=False)
    poutcome = Column(String(32), nullable=False)
    emp_var_rate = Column(Float, nullable=False)
    cons_price_idx = Column(Float, nullable=False)
    cons_conf_idx = Column(Float, nullable=False)
    euribor3m = Column(Float, nullable=False)
    nr_employed = Column(Float, nullable=False)

    # Label & provenance metadata
    actual_subscribed = Column(String(16), nullable=True)
    source = Column(String(32), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)

    predictions = relationship(
        "Prediction",
        back_populates="customer",
        cascade="all, delete-orphan",
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    customer_id = Column(
        Integer,
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    subscription_probability = Column(Float, nullable=False)
    prediction = Column(String(8), nullable=False)
    prioritize_customer = Column(Boolean, nullable=False, index=True)
    threshold = Column(Float, nullable=False)
    predicted_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)

    customer = relationship("Customer", back_populates="predictions")
