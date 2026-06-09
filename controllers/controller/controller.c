/* ================================================================
   CONTROLLER 1  —  IK FINDER
   Run this controller ONCE to compute joint angles for every
   target position.  The console will print ready-to-paste arrays.
   Copy them into controller_2_sorting.c, then switch controllers.

   HOW TO USE:
   1. Measure each bin's translation from the Webots scene tree
      (click the bin node → read "translation" field → x y z)
   2. Measure the robot base translation the same way
   3. Fill in the TARGET_* defines below
   4. Assign this controller to the UR5e robot and run
   5. Watch the robot visit each target; read the console output
   6. Paste the printed arrays into Controller 2
   ================================================================ */

#include <webots/robot.h>
#include <webots/motor.h>
#include <webots/position_sensor.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

#define TIME_STEP 32

/* ----------------------------------------------------------------
   STEP 1 — Fill in your bin positions (world frame, in metres)
            and the robot base position (world frame).
            Robot-frame position = world_pos - robot_base.
   ---------------------------------------------------------------- */

/* Robot base translation from Webots scene tree */
#define BASE_X  0.0
#define BASE_Y  0.0
#define BASE_Z  0.0

/* Bin centres (world frame) — read from scene tree translation fields */
/* Gripper target height (z) = bin floor z + some clearance (e.g. 0.15 m) */
#define HOME_X    0.00   /* above the conveyor pick zone */
#define HOME_Y    0.00
#define HOME_Z    0.50

#define RED_X     0.60   /* ← replace with your scene measurements */
#define RED_Y     0.20
#define RED_Z     0.35

#define GREEN_X   0.60
#define GREEN_Y   0.00
#define GREEN_Z   0.35

#define BLUE_X    0.60
#define BLUE_Y   -0.20
#define BLUE_Z    0.35

/* ----------------------------------------------------------------
   UR5e DH Parameters  (standard DH convention)
   {a_i, d_i, alpha_i}  for i = 1..6
   ---------------------------------------------------------------- */
static const double A[6]     = {0,       -0.425,  -0.3922,  0,       0,       0      };
static const double D[6]     = {0.1625,   0,       0,        0.1333,  0.0997,  0.0996 };
static const double AL[6]    = {M_PI/2,   0,       0,        M_PI/2, -M_PI/2,  0      };

/* ----------------------------------------------------------------
   DH transformation matrix for joint index i (0-based) at theta
   ---------------------------------------------------------------- */
static void dh_matrix(double theta, int i, double T[4][4]) {
  double ct = cos(theta), st = sin(theta);
  double ca = cos(AL[i]), sa = sin(AL[i]);
  T[0][0]=ct;  T[0][1]=-st*ca;  T[0][2]= st*sa;  T[0][3]=A[i]*ct;
  T[1][0]=st;  T[1][1]= ct*ca;  T[1][2]=-ct*sa;  T[1][3]=A[i]*st;
  T[2][0]=0;   T[2][1]= sa;     T[2][2]= ca;     T[2][3]=D[i];
  T[3][0]=0;   T[3][1]= 0;      T[3][2]= 0;      T[3][3]=1;
}

/* 4×4 matrix multiply: C = A * B */
static void mat4_mul(double A[4][4], double B[4][4], double C[4][4]) {
  double tmp[4][4];
  memset(tmp, 0, sizeof(tmp));
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      for (int k = 0; k < 4; k++)
        tmp[i][j] += A[i][k] * B[k][j];
  memcpy(C, tmp, sizeof(tmp));
}

/* ----------------------------------------------------------------
   Forward Kinematics
   q[4] = {shoulder_lift, elbow, wrist_1, wrist_2}
   shoulder_pan (theta1) = 0, wrist_3 (theta6) = 0  (fixed)
   Returns end-effector position pos[3] = {x, y, z}
   ---------------------------------------------------------------- */
static void fk(const double q[4], double pos[3]) {
  double thetas[6] = {0.0, q[0], q[1], q[2], q[3], 0.0};
  double result[4][4], Ti[4][4], tmp[4][4];

  /* Identity */
  memset(result, 0, sizeof(result));
  result[0][0] = result[1][1] = result[2][2] = result[3][3] = 1.0;

  for (int i = 0; i < 6; i++) {
    dh_matrix(thetas[i], i, Ti);
    mat4_mul(result, Ti, tmp);
    memcpy(result, tmp, sizeof(result));
  }
  pos[0] = result[0][3];
  pos[1] = result[1][3];
  pos[2] = result[2][3];
}

/* ----------------------------------------------------------------
   Numerical Jacobian  (3 × 4, position only)
   Finite-difference from the analytical FK — no sim stepping needed
   ---------------------------------------------------------------- */
#define DH 1e-4   /* perturbation step (radians) */

static void jacobian(const double q[4], double J[3][4]) {
  double p0[3], p1[3], qh[4];
  fk(q, p0);
  for (int j = 0; j < 4; j++) {
    memcpy(qh, q, 4 * sizeof(double));
    qh[j] += DH;
    fk(qh, p1);
    J[0][j] = (p1[0] - p0[0]) / DH;
    J[1][j] = (p1[1] - p0[1]) / DH;
    J[2][j] = (p1[2] - p0[2]) / DH;
  }
}

/* ----------------------------------------------------------------
   3×3 matrix inversion  (Cramer's rule)
   ---------------------------------------------------------------- */
static int invert3(double A[3][3], double Ai[3][3]) {
  double det = A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1])
             - A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])
             + A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);
  if (fabs(det) < 1e-12) return 0;
  double id = 1.0 / det;
  Ai[0][0] =  (A[1][1]*A[2][2]-A[2][1]*A[1][2])*id;
  Ai[0][1] = -(A[0][1]*A[2][2]-A[0][2]*A[2][1])*id;
  Ai[0][2] =  (A[0][1]*A[1][2]-A[0][2]*A[1][1])*id;
  Ai[1][0] = -(A[1][0]*A[2][2]-A[1][2]*A[2][0])*id;
  Ai[1][1] =  (A[0][0]*A[2][2]-A[0][2]*A[2][0])*id;
  Ai[1][2] = -(A[0][0]*A[1][2]-A[1][0]*A[0][2])*id;
  Ai[2][0] =  (A[1][0]*A[2][1]-A[2][0]*A[1][1])*id;
  Ai[2][1] = -(A[0][0]*A[2][1]-A[2][0]*A[0][1])*id;
  Ai[2][2] =  (A[0][0]*A[1][1]-A[1][0]*A[0][1])*id;
  return 1;
}

/* ----------------------------------------------------------------
   Damped Least-Squares IK step  (adaptive damping)
   dq = J^T * (J*J^T + λ²I)^-1 * error

   λ starts at LAMBDA_MAX and shrinks toward LAMBDA_MIN as the
   error decreases — large damping keeps stability far from the
   target; small damping gives precision on final approach.
   ---------------------------------------------------------------- */
#define LAMBDA_MAX  0.10    /* damping when error is large  */
#define LAMBDA_MIN  0.001   /* damping when error is tiny   */
#define LAMBDA_SCALE 0.05   /* error value that sets the midpoint of the ramp */

static void dls_step(double J[3][4], const double err[3],
                     double norm, double dq[4]) {
  /* Adaptive λ: linearly interpolated in log-space by error magnitude */
  double t = norm / LAMBDA_SCALE;          /* 0 = near target, >1 = far  */
  if (t > 1.0) t = 1.0;
  double lam = LAMBDA_MIN + t * (LAMBDA_MAX - LAMBDA_MIN);

  /* JJT = J * J^T  (3×3) */
  double JJT[3][3];
  memset(JJT, 0, sizeof(JJT));
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      for (int k = 0; k < 4; k++)
        JJT[i][j] += J[i][k] * J[j][k];

  /* A = JJT + λ²I */
  double A[3][3], Ai[3][3];
  memcpy(A, JJT, sizeof(A));
  for (int i = 0; i < 3; i++) A[i][i] += lam * lam;

  invert3(A, Ai);

  /* tmp = Ai * err  (3-vector) */
  double tmp[3] = {0, 0, 0};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      tmp[i] += Ai[i][j] * err[j];

  /* dq = J^T * tmp  (4-vector) */
  for (int k = 0; k < 4; k++) {
    dq[k] = 0;
    for (int i = 0; i < 3; i++)
      dq[k] += J[i][k] * tmp[i];
  }
}

/* ----------------------------------------------------------------
   IK Solver — iterates until position error < IK_TOL
   target[3] : desired end-effector position in robot base frame
   q_init[4] : initial joint angle guess
   q_out[4]  : solution
   Returns number of iterations, or -1 if did not converge.

   Progress is printed every PRINT_EVERY iterations so you can
   watch the error shrink in the Webots console.
   ---------------------------------------------------------------- */
#define IK_MAX_ITER  10000   /* generous budget for tight tolerance */
#define IK_TOL       1e-6    /* 0.001 mm — effectively zero        */
#define IK_MAX_STEP  0.05    /* max radians per step               */
#define PRINT_EVERY  500     /* print error progress every N iters */

static int solve_ik(const double target[3],
                    const double q_init[4],
                    double q_out[4]) {
  double q[4];
  memcpy(q, q_init, 4 * sizeof(double));

  double initial_err = -1.0;

  for (int iter = 0; iter < IK_MAX_ITER; iter++) {
    double pos[3], err[3];
    fk(q, pos);

    double norm = 0;
    for (int i = 0; i < 3; i++) {
      err[i] = target[i] - pos[i];
      norm  += err[i] * err[i];
    }
    norm = sqrt(norm);

    /* Store initial error for comparison */
    if (iter == 0) initial_err = norm;

    /* Print progress */
    if (iter == 0 || (iter + 1) % PRINT_EVERY == 0)
      printf("  iter %5d : |error| = %.8f m  (%.4f mm)\n",
             iter, norm, norm * 1000.0);

    /* Convergence check */
    if (norm < IK_TOL) {
      printf("  iter %5d : |error| = %.8f m  → CONVERGED\n", iter, norm);
      printf("  Error reduced from %.6f m  to  %.6f m  (%.2f%% reduction)\n",
             initial_err, norm,
             (initial_err > 0) ? (1.0 - norm / initial_err) * 100.0 : 100.0);
      memcpy(q_out, q, 4 * sizeof(double));
      return iter;
    }

    double J[3][4], dq[4];
    jacobian(q, J);
    dls_step(J, err, norm, dq);

    /* Clamp step size to prevent instability */
    for (int j = 0; j < 4; j++) {
      if (dq[j] >  IK_MAX_STEP) dq[j] =  IK_MAX_STEP;
      if (dq[j] < -IK_MAX_STEP) dq[j] = -IK_MAX_STEP;
      q[j] += dq[j];
    }
  }

  /* Did not converge — report final state */
  double pos_final[3];
  fk(q, pos_final);
  double final_err = sqrt(pow(pos_final[0]-target[0],2) +
                          pow(pos_final[1]-target[1],2) +
                          pow(pos_final[2]-target[2],2));
  printf("  WARNING: did not reach IK_TOL after %d iterations\n", IK_MAX_ITER);
  printf("  Initial error: %.6f m   Final error: %.6f m\n",
         initial_err, final_err);
  printf("  Try a different q_init or increase IK_MAX_ITER.\n");
  memcpy(q_out, q, 4 * sizeof(double));
  return -1;
}

/* ================================================================
   MAIN
   ================================================================ */
int main(int argc, char **argv) {
  wb_robot_init();

  /* --- Motors --- */
  WbDeviceTag motors[4];
  motors[0] = wb_robot_get_device("shoulder_lift_joint");
  motors[1] = wb_robot_get_device("elbow_joint");
  motors[2] = wb_robot_get_device("wrist_1_joint");
  motors[3] = wb_robot_get_device("wrist_2_joint");

  double speed = 1.0;
  for (int i = 0; i < 4; i++)
    wb_motor_set_velocity(motors[i], speed);

  /* --- Position sensors (to verify the robot reached position) --- */
  WbDeviceTag sensors[4];
  const char *sensor_names[4] = {
    "shoulder_lift_joint_sensor",
    "elbow_joint_sensor",
    "wrist_1_joint_sensor",
    "wrist_2_joint_sensor"
  };
  for (int i = 0; i < 4; i++) {
    sensors[i] = wb_robot_get_device(sensor_names[i]);
    wb_position_sensor_enable(sensors[i], TIME_STEP);
  }

  /* ----------------------------------------------------------------
     Define targets in robot-base frame
     = world_position - robot_base_position
     ---------------------------------------------------------------- */
  #define N_TARGETS 4
  const char *target_names[N_TARGETS] = {
    "HOME (above conveyor)",
    "RED bin",
    "GREEN bin",
    "BLUE bin"
  };

  double targets[N_TARGETS][3] = {
    {HOME_X  - BASE_X, HOME_Y  - BASE_Y, HOME_Z  - BASE_Z},
    {RED_X   - BASE_X, RED_Y   - BASE_Y, RED_Z   - BASE_Z},
    {GREEN_X - BASE_X, GREEN_Y - BASE_Y, GREEN_Z - BASE_Z},
    {BLUE_X  - BASE_X, BLUE_Y  - BASE_Y, BLUE_Z  - BASE_Z},
  };

  /* Initial guess — adjust if IK fails to converge */
  double q_init[4] = {-1.0, 1.5, -1.5, -1.5};

  /* Store results */
  double results[N_TARGETS][4];
  int    converged[N_TARGETS];

  /* ================================================================
     Run IK for each target, move robot there, print results
     ================================================================ */
  printf("\n========================================\n");
  printf("  UR5e IK FINDER  —  Controller 1\n");
  printf("========================================\n");

  /* Verify FK at home (all zeros) so you can check offset */
  double pos_home[3];
  double q_zero[4] = {0, 0, 0, 0};
  fk(q_zero, pos_home);
  printf("\nFK check (all joints = 0): x=%.4f  y=%.4f  z=%.4f\n",
         pos_home[0], pos_home[1], pos_home[2]);
  printf("If this doesn't match the robot's rest position in Webots,\n");
  printf("adjust BASE_X/Y/Z or the target defines at the top.\n\n");

  for (int t = 0; t < N_TARGETS; t++) {
    printf("--- Solving: %s ---\n", target_names[t]);
    printf("Target (robot frame): x=%.4f  y=%.4f  z=%.4f\n",
           targets[t][0], targets[t][1], targets[t][2]);

    double q_sol[4];
    int iters = solve_ik(targets[t], q_init, q_sol);

    /* --- Error report: compare original target vs FK of solution --- */
    double pos_sol[3];
    fk(q_sol, pos_sol);
    double ex  = pos_sol[0] - targets[t][0];
    double ey  = pos_sol[1] - targets[t][1];
    double ez  = pos_sol[2] - targets[t][2];
    double err = sqrt(ex*ex + ey*ey + ez*ez);

    converged[t] = (iters >= 0);
    memcpy(results[t], q_sol, sizeof(q_sol));

    printf("\n  --- Position error breakdown ---\n");
    printf("  Target   : x=%.6f  y=%.6f  z=%.6f\n",
           targets[t][0], targets[t][1], targets[t][2]);
    printf("  Achieved : x=%.6f  y=%.6f  z=%.6f\n",
           pos_sol[0], pos_sol[1], pos_sol[2]);
    printf("  Delta    : dx=%.6f  dy=%.6f  dz=%.6f\n", ex, ey, ez);
    printf("  |error|  : %.8f m  (%.5f mm)  %s\n",
           err, err * 1000.0,
           (iters >= 0) ? "CONVERGED (zeroed)" : "NOT CONVERGED");
    printf("  Joints [shoulder_lift, elbow, wrist_1, wrist_2]:\n");
    printf("    { %.5f, %.5f, %.5f, %.5f }\n\n",
           q_sol[0], q_sol[1], q_sol[2], q_sol[3]);

    /* Use solution as starting guess for next target (warm start) */
    memcpy(q_init, q_sol, sizeof(q_sol));

    /* Move robot to this position so you can visually verify */
    for (int j = 0; j < 4; j++)
      wb_motor_set_position(motors[j], q_sol[j]);

    /* Wait ~3 s for the robot to settle */
    for (int step = 0; step < 90; step++)
      wb_robot_step(TIME_STEP);

    /* Read actual sensor positions after settling */
    printf("Sensor readout after settling:\n");
    printf("  shoulder_lift=%.4f  elbow=%.4f  wrist_1=%.4f  wrist_2=%.4f\n\n",
           wb_position_sensor_get_value(sensors[0]),
           wb_position_sensor_get_value(sensors[1]),
           wb_position_sensor_get_value(sensors[2]),
           wb_position_sensor_get_value(sensors[3]));
  }

  /* ================================================================
     Final output: ready-to-paste arrays for Controller 2
     ================================================================ */
  printf("\n========================================\n");
  printf("  COPY-PASTE INTO controller_2_sorting.c\n");
  printf("========================================\n\n");
  printf("static const double TARGET_HOME[]  = { %.5f, %.5f, %.5f, %.5f };\n",
         results[0][0], results[0][1], results[0][2], results[0][3]);
  printf("static const double TARGET_RED[]   = { %.5f, %.5f, %.5f, %.5f };\n",
         results[1][0], results[1][1], results[1][2], results[1][3]);
  printf("static const double TARGET_GREEN[] = { %.5f, %.5f, %.5f, %.5f };\n",
         results[2][0], results[2][1], results[2][2], results[2][3]);
  printf("static const double TARGET_BLUE[]  = { %.5f, %.5f, %.5f, %.5f };\n\n",
         results[3][0], results[3][1], results[3][2], results[3][3]);

  /* Park the robot at HOME before you switch controllers */
  printf("Parking robot at HOME position...\n");
  for (int j = 0; j < 4; j++)
    wb_motor_set_position(motors[j], results[0][j]);
  for (int step = 0; step < 90; step++)
    wb_robot_step(TIME_STEP);

  printf("Done. Switch to controller_2_sorting.c\n");
  wb_robot_cleanup();
  return 0;
}