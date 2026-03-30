import logging, time
from pathlib import Path
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
N_ROWS = 1_000_000
RNG = np.random.default_rng(42)

def generate_customers(n=N_ROWS):
    logger.info(f"Generating {n:,} customer records...")
    t0 = time.time()
    tenure = RNG.integers(1, 73, n)
    age = RNG.integers(18, 80, n)
    senior = (age >= 65).astype(int)
    contract = RNG.choice(["Month-to-month","One year","Two year"], n, p=[0.55,0.25,0.20])
    paperless = RNG.choice([0,1], n, p=[0.4,0.6])
    payment = RNG.choice(["Electronic check","Mailed check","Bank transfer","Credit card"], n, p=[0.34,0.23,0.22,0.21])
    phone = RNG.choice([0,1], n, p=[0.1,0.9])
    lines = RNG.choice([0,1], n, p=[0.5,0.5]) * phone
    internet = RNG.choice(["DSL","Fiber optic","No"], n, p=[0.35,0.44,0.21])
    sec = RNG.choice([0,1], n, p=[0.5,0.5])
    backup = RNG.choice([0,1], n, p=[0.45,0.55])
    devprot = RNG.choice([0,1], n, p=[0.45,0.55])
    support_svc = RNG.choice([0,1], n, p=[0.5,0.5])
    tv = RNG.choice([0,1], n, p=[0.4,0.6])
    movies = RNG.choice([0,1], n, p=[0.4,0.6])
    base = np.where(internet=="Fiber optic", 70, 45)
    monthly = (base + lines*10 + sec*5 + backup*5 + devprot*5 + support_svc*5 + tv*8 + movies*8 + RNG.normal(0,2,n)).clip(18,120)
    total = (monthly * tenure + RNG.normal(0,20,n)).clip(0)
    tickets = RNG.integers(0,10,n)
    complaints = RNG.integers(0,5,n)
    last_login = RNG.integers(0,365,n)
    gb = RNG.exponential(50,n).clip(0,500)
    logins = RNG.integers(0,31,n)

    # Much stronger signal, much less noise → higher achievable AUC
    churn_logit = (
        2.5*(contract=="Month-to-month").astype(float)
        + 1.2*(internet=="Fiber optic").astype(float)
        - 0.08*tenure
        + 0.30*tickets
        + 0.50*complaints
        + 0.015*monthly
        + 0.005*last_login
        - 2.5*(contract=="Two year").astype(float)
        - 0.8*sec
        - 0.6*support_svc
        - 0.05*logins
        + 0.3*senior
        - 0.01*tenure*tenure/72   # nonlinear tenure effect
        + RNG.normal(0, 0.25, n)  # much less noise than before
        - 2.2
    )
    prob = 1/(1+np.exp(-churn_logit))
    churn = RNG.binomial(1, prob)

    df = pd.DataFrame({
        "customer_id":[f"CUST_{i:08d}" for i in range(n)],
        "tenure_months":tenure,"age":age,"senior_citizen":senior,
        "contract_type":contract,"paperless_billing":paperless,"payment_method":payment,
        "phone_service":phone,"multiple_lines":lines,"internet_service":internet,
        "online_security":sec,"online_backup":backup,"device_protection":devprot,
        "tech_support":support_svc,"streaming_tv":tv,"streaming_movies":movies,
        "monthly_charges":monthly.round(2),"total_charges":total.round(2),
        "support_tickets":tickets,"num_complaints":complaints,
        "days_since_last_login":last_login,"avg_monthly_gb":gb.round(2),
        "login_frequency":logins,"churn":churn,
    })
    logger.info(f"Generated {n:,} rows in {time.time()-t0:.1f}s | Churn rate: {churn.mean():.1%}")
    return df

if __name__ == "__main__":
    df = generate_customers()
    path = RAW_DIR/"customers.csv"
    df.to_csv(path, index=False)
    logger.info(f"Saved {path} ({path.stat().st_size/1e6:.1f} MB)")
