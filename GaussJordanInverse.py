# Code for Finding the Inverse of a Given Matrix Using the Gauss-Jordan Method.

import numpy as np

def gauss_jordan_inverse(matrix):
    """
    Finds the inverse of a square matrix using the Gauss-Jordan elimination method.

    Args:
        matrix (list of lists or numpy.ndarray): The square matrix to invert.

    Returns:
        numpy.ndarray or None: The inverse of the matrix if it exists, otherwise None.
    """
    if not isinstance(matrix, (list, np.ndarray)):
        # This check is more for internal consistency if the function is called directly
        # with a non-list/non-ndarray. User input will always be processed into a list first.
        raise TypeError("Input must be a list of lists or a NumPy array.")

    A = np.array(matrix, dtype=float)

    rows, cols = A.shape

    if rows != cols:
        print("Error: Matrix must be square to find its inverse.")
        return None

    n = rows
    
    # Create an augmented matrix [A | I]
    # where I is the identity matrix of the same size as A
    augmented_matrix = np.hstack((A, np.eye(n)))

    # Perform Gauss-Jordan elimination
    for i in range(n):
        # Find pivot (the largest absolute value in the current column below or at current row)
        pivot_row = i
        for k in range(i + 1, n):
            if abs(augmented_matrix[k, i]) > abs(augmented_matrix[pivot_row, i]):
                pivot_row = k
        
        # Swap current row with pivot row
        augmented_matrix[[i, pivot_row]] = augmented_matrix[[pivot_row, i]]

        # Check for singular matrix (determinant is 0)
        # Using a small tolerance for floating point comparison to avoid issues with near-zero pivots
        if abs(augmented_matrix[i, i]) < 1e-9:  # Using a small epsilon for near-zero check
            print("Error: Matrix is singular and cannot be inverted.")
            return None

        # Normalize the pivot row: make the pivot element 1
        divisor = augmented_matrix[i, i]
        augmented_matrix[i, :] = augmented_matrix[i, :] / divisor

        # Make all other elements in the current column zero
        for j in range(n):
            if i != j:
                factor = augmented_matrix[j, i]
                augmented_matrix[j, :] = augmented_matrix[j, :] - factor * augmented_matrix[i, :]

    # The right half of the augmented matrix is now the inverse matrix
    inverse_matrix = augmented_matrix[:, n:]
    return inverse_matrix

# --- Universal Input and Usage ---
if __name__ == "__main__":
    while True:
        try:
            n_str = input("Enter the size of the square matrix (e.g., 3 for a 3x3 matrix): ")
            n = int(n_str)
            if n <= 0:
                print("Matrix size must be a positive integer.")
                continue
            break
        except ValueError:
            print("Invalid input. Please enter an integer.")

    user_matrix = []
    print(f"\nEnter the elements of the {n}x{n} matrix row by row.")
    print("Separate elements in a row with spaces (e.g., '1 2 3'):")

    for i in range(n):
        while True:
            try:
                row_str = input(f"Enter row {i+1}: ")
                row_elements = list(map(float, row_str.split()))
                if len(row_elements) != n:
                    print(f"Error: Row {i+1} must contain exactly {n} elements. Please try again.")
                else:
                    user_matrix.append(row_elements)
                    break
            except ValueError:
                print("Invalid input. Please enter numbers separated by spaces.")

    print("\n--- Your Input Matrix ---")
    print(np.array(user_matrix))

    inverse = gauss_jordan_inverse(user_matrix)

    if inverse is not None:
        print("\n--- Calculated Inverse Matrix ---")
        # Use np.set_printoptions to display cleaner output for small numbers
        np.set_printoptions(precision=4, suppress=True) 
        print(inverse)

        print("\n--- Verification (Original * Inverse) ---")
        original_np = np.array(user_matrix)
        product = np.dot(original_np, inverse)
        print(product)
        print("\n(Note: Values very close to zero, like e-15, are treated as zero due to floating-point precision.)")
