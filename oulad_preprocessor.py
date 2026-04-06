import pandas as pd
import numpy as np

def preprocess_oulad_data(vle_path, info_path, assessments_path, student_assessment_path):
    """
    Preprocesses the OULAD dataset to generate student access and scores data.

    Args:
        vle_path (str): Path to the studentVle.csv file.
        info_path (str): Path to the studentInfo.csv file.
        assessments_path (str): Path to the assessments.csv file.
        student_assessment_path (str): Path to the studentAssessment.csv file.

    Returns:
        tuple: A tuple containing two DataFrames:
               - df_access: DataFrame with student access counts for each resource type.
               - df_scores: DataFrame with student exam scores.
    """
    print("Loading OULAD data...")
    df_vle = pd.read_csv(vle_path)
    df_info = pd.read_csv(info_path)
    df_assessments = pd.read_csv(assessments_path)
    df_student_assessment = pd.read_csv(student_assessment_path)

    print("Preprocessing OULAD data...")

    # 1. Create the student access DataFrame
    # Pivot the VLE data to get access counts per site for each student
    # We will sum the 'sum_click' for each student and site combination
    df_vle.columns = [c.strip() for c in df_vle.columns]
    df_access = df_vle.groupby(['id_student', 'id_site'])['sum_click'].sum().unstack(fill_value=0)
    

    # 2. Create the student scores DataFrame
    # Get the final exam scores for each student
    exam_assessments = df_assessments[df_assessments['assessment_type'] == 'Exam']
    df_exam_scores = df_student_assessment[df_student_assessment['id_assessment'].isin(exam_assessments['id_assessment'])]
    
    # Use the score as the exam_score
    df_exam_scores = df_exam_scores[['id_student', 'score']].rename(columns={'score': 'exam_score'})
    
    # In case a student has multiple exam attempts, we can average them, or take the max. Let's take the max.
    df_scores = df_exam_scores.groupby('id_student').max().reset_index()

    # 3. Align the data
    # Ensure both dataframes have the same students
    common_students = np.intersect1d(df_access.index, df_scores['id_student'])
    df_access = df_access.loc[common_students]
    df_scores = df_scores[df_scores['id_student'].isin(common_students)]

    # Set student_id as the index for both
    df_access.index.name = 'student_id'
    df_scores = df_scores.set_index('id_student')

    print(f"✓ Preprocessed data for {len(common_students)} students.")

    return df_access, df_scores

if __name__ == '__main__':
    # This part allows the script to be run directly to generate the files
    # You will need to download the OULAD dataset and place the files in the same directory
    
    # Find the OULAD files in the current directory
    import os
    
    try:
        vle_file = 'studentVle.csv'
        info_file = 'studentInfo.csv'
        assessments_file = 'assessments.csv'
        student_assessment_file = 'studentAssessment.csv'

        if not all(os.path.exists(f) for f in [vle_file, info_file, assessments_file, student_assessment_file]):
            print("OULAD files not found. Please download them and place them in the current directory.")
            print("Files needed: studentVle.csv, studentInfo.csv, assessments.csv, studentAssessment.csv")
        else:
            df_access, df_scores = preprocess_oulad_data(vle_file, info_file, assessments_file, student_assessment_file)
            
            # Save the preprocessed data to new CSV files
            df_access.to_csv('student_access_oulad.csv')
            df_scores.to_csv('student_scores_oulad.csv')
            
            print("\n✓ Preprocessed OULAD data saved to:")
            print("- student_access_oulad.csv")
            print("- student_scores_oulad.csv")

    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure the OULAD CSV files are in the same directory as this script.")

