import train
import inference


def main():
    print("=" * 60)
    print("PIPELINE - WINE QUALITY")
    print("=" * 60)
    train.run_training()
    print("\n" + "=" * 60)
    print("MODULO DE INFERENCIA")
    print("=" * 60)
    inference.demo()


if __name__ == "__main__":
    main()
