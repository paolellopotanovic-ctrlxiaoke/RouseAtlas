"""GPU0 joins the shared IDPFold2 queue after the OpenMM matrix is complete."""
from stage1_idpfold2_gpu import run_worker


if __name__ == '__main__':
    run_worker(reverse=True)
