from sklearn.model_selection import train_test_split

from dataset_loader import load_dataset


X, y, files = load_dataset("data/raw/train")


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\n==============================")
print("       TRAIN / TEST SPLIT")
print("==============================")

print("\nDataset complet :")
print("X :", X.shape)
print("y :", y.shape)

print("\nTrain :")
print("X_train :", X_train.shape)
print("y_train :", y_train.shape)

print("\nTest :")
print("X_test :", X_test.shape)
print("y_test :", y_test.shape)



print("\n TRAIN ")

print("Normal :", (y_train == 0).sum())
print("Abnormal :", (y_train == 1).sum())

print("\nTEST ")

print("Normal :", (y_test == 0).sum())
print("Abnormal :", (y_test == 1).sum())