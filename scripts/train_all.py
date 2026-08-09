from train_heart import train_heart
from train_readmission import train_readmission


def main():

    print("=" * 70)
    print("HealthRisk AI Model Training")
    print("=" * 70)

    train_heart()

    print("\n")

    train_readmission()

    print("\n")
    print("=" * 70)
    print("All Models Trained Successfully")
    print("=" * 70)


if __name__ == "__main__":
    main()