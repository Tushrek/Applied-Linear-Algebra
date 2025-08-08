import numpy as np

def gauss_elimination(A, b):
    if A.shape[0] != A.shape[1]:
        print("Error: Coefficient matrix A must be square.")
        return None
    if A.shape[0] != b.shape[0]:
        print("Error: Dimensions of A and b are incompatible.")
        return None

    n = len(b)
    M = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    
    for i in range(n):
        pivot_row = i
        for j in range(i + 1, n):
            if abs(M[j, i]) > abs(M[pivot_row, i]):
                pivot_row = j
        if pivot_row != i:
            M[[i, pivot_row]] = M[[pivot_row, i]]
        if M[i, i] == 0:
            print("Error: Matrix is singular. No unique solution exists.")
            return None
        for j in range(i + 1, n):
            factor = M[j, i] / M[i, i]
            M[j, :] = M[j, :] - factor * M[i, :]
    
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        sum_ax = np.dot(M[i, i+1:n], x[i+1:n])
        x[i] = (M[i, n] - sum_ax) / M[i, i]

    return x

if __name__ == "__main__":
    n = int(input("Enter the number of variables: "))
    print("Enter the coefficient matrix A row by row (space separated):")
    A = np.array([list(map(float, input().split())) for _ in range(n)])
    
    print("Enter the constant vector b (space separated):")
    b = np.array(list(map(float, input().split())))
    
    solution = gauss_elimination(A, b)
    if solution is not None:
        print("\n✅ Solution:")
        for i, val in enumerate(solution):
            print(f"x{i+1} = {val:.4f}")
