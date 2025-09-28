"""Minimal Airflow DAG for model retraining (optional)."""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python_operator import PythonOperator
from airflow.operators.bash_operator import BashOperator

def retrain_model():
    """Retrain the recommendation model."""
    import subprocess
    try:
        result = subprocess.run([
            'python', 'ml/train.py',
            '--data-dir', 'data',
            '--save-dir', 'models',
            '--epochs', '50',
            '--batch-size', '128'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("Model retraining completed successfully")
        else:
            print(f"Model retraining failed: {result.stderr}")
            raise Exception("Training failed")
            
    except Exception as e:
        print(f"Error in retraining: {e}")
        raise

default_args = {
    'owner': 'saralintern-ml',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5)
}

dag = DAG(
    'model_retraining',
    default_args=default_args,
    description='Retrain SaralIntern recommendation model',
    schedule_interval=timedelta(days=7),  # Weekly retraining
    catchup=False
)

retrain_task = PythonOperator(
    task_id='retrain_model',
    python_callable=retrain_model,
    dag=dag
)

export_task = BashOperator(
    task_id='export_tflite',
    bash_command='python ml/export_tflite.py --saved_model models/saved_model --tflite_out models/student_quant.tflite --quantize full',
    dag=dag
)

retrain_task >> export_task