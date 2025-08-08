import numpy as np

def gauss_jordan(A, b):
    """Solve system of linear equations Ax = b using Gauss-Jordan elimination."""
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensions of A and b must match.")

    n = len(b)
    # Form the augmented matrix
    M = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    for i in range(n):
        # Find pivot row (partial pivoting)
        pivot_row = np.argmax(abs(M[i:, i])) + i
        if M[pivot_row, i] == 0:
            raise ValueError("Matrix is singular — no unique solution.")
        if pivot_row != i:
            M[[i, pivot_row]] = M[[pivot_row, i]]

        # Make pivot element = 1
        M[i] = M[i] / M[i, i]

        # Eliminate all other entries in column i
        for j in range(n):
            if j != i:
                M[j] = M[j] - M[j, i] * M[i]

    # Solution is the last column
    return M[:, -1]

if __name__ == "__main__":
    n = int(input("Enter the number of variables: "))
    print("Enter the coefficient matrix A row by row (space separated):")
    A = np.array([list(map(float, input().split())) for _ in range(n)])
    
    print("Enter the constant vector b (space separated):")
    b = np.array(list(map(float, input().split())))
    
    solution = gauss_jordan(A, b)
    print("\n✅ Solution:")
    for i, val in enumerate(solution):
        print(f"x{i+1} = {val:.4f}")
