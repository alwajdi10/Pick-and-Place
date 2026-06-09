% =========================================================================
%  UR5e  —  Minimum-Time Inverse Kinematics Controller (Webots / MATLAB)
%
%  IK  : Jacobian damped-least-squares (numerical, iterative)
%  OC  : Bang-bang time-optimal control per joint
%         derived from Pontryagin's Minimum Principle on the double
%         integrator  q'' = u,  |u| <= A_MAX,  |q'| <= V_MAX
%         Switching surface: S(e, e') = e'|e'|/(2·A_MAX) + e = 0
%         Optimal law:   u* = +A_MAX  if S < 0
%                        u* = -A_MAX  if S > 0
%         Expressed as a velocity reference so Webots motors execute it.
% =========================================================================

TIME_STEP = 32;          % ms — must match your world file
wb_robot_init();

% ── UR5e DH parameters (standard DH convention) ──────────────────────────────
%        d        a         alpha
DH_D     = [0.1625,  0,        0,       0.1333,  0.0997,  0.0996];
DH_A     = [0,      -0.425,   -0.3922,  0,       0,       0     ];
DH_ALPHA = [pi/2,   0,        0,        pi/2,   -pi/2,    0     ];

N_JOINTS = 6;

% ── Physical limits ───────────────────────────────────────────────────────────
V_MAX   = 1.5;   % rad/s   — Webots UR5e default max
A_MAX   = 4.0;   % rad/s²  — used by bang-bang switching curve
Q_MIN   = -2*pi * ones(1, N_JOINTS);
Q_MAX   =  2*pi * ones(1, N_JOINTS);

% ── IK settings ──────────────────────────────────────────────────────────────
IK_LAMBDA   = 0.05;    % damping factor (prevents singularity blow-up)
IK_MAX_ITER = 300;
IK_TOL      = 5e-5;    % position error threshold (m) — tighter = more exact

% ── Convergence thresholds ────────────────────────────────────────────────────
JOINT_TOL = 1e-3;      % rad   — "arrived at target angle"
VEL_TOL   = 0.02;      % rad/s — "effectively stopped"

% =========================================================================
%  TARGET END-EFFECTOR POSITION  ← change this to test
% =========================================================================
TARGET_XYZ = [0.30; 0.20; 0.50];   % metres, in UR5e base frame

% ── Joint names ───────────────────────────────────────────────────────────────
JOINT_NAMES = { ...
    'shoulder_pan_joint',  ...
    'shoulder_lift_joint', ...
    'elbow_joint',         ...
    'wrist_1_joint',       ...
    'wrist_2_joint',       ...
    'wrist_3_joint'        ...
};

% ── Get Webots device handles ─────────────────────────────────────────────────
motors  = zeros(1, N_JOINTS);
sensors = zeros(1, N_JOINTS);
for k = 1:N_JOINTS
    motors(k)  = wb_robot_get_device(JOINT_NAMES{k});
    sensors(k) = wb_robot_get_device([JOINT_NAMES{k} '_sensor']);
    wb_position_sensor_enable(sensors(k), TIME_STEP);

    % Put every motor in VELOCITY CONTROL mode (position = Inf)
    % Bang-bang will command velocities directly.
    wb_motor_set_position(motors(k), Inf);
    wb_motor_set_velocity(motors(k), 0.0);
end

% ── Step once to get valid sensor readings ────────────────────────────────────
wb_robot_step(TIME_STEP);
q_now = zeros(1, N_JOINTS);
for k = 1:N_JOINTS
    q_now(k) = wb_position_sensor_get_value(sensors(k));
end

fprintf('\n=== UR5e Minimum-Time IK Controller ===\n');
fprintf('Target XYZ : [%.4f  %.4f  %.4f] m\n', TARGET_XYZ);
fprintf('Initial q  : '); fprintf('%.4f  ', q_now); fprintf('\n');

% =========================================================================
%  STEP 1 — SOLVE IK OFFLINE (once, before the control loop)
% =========================================================================
fprintf('[IK] Solving ...\n');
q_ik = q_now(:);    % column vector, initial guess = current pose
ik_converged = false;

for iter = 1:IK_MAX_ITER
    T_ee = fk_ur5e(q_ik, DH_D, DH_A, DH_ALPHA);
    pos  = T_ee(1:3, 4);
    err  = TARGET_XYZ - pos;

    if norm(err) < IK_TOL
        fprintf('[IK] Converged in %d iterations | residual = %.2e m\n', ...
                iter, norm(err));
        ik_converged = true;
        break;
    end

    J   = jacobian_pos(q_ik, DH_D, DH_A, DH_ALPHA);          % 3×6
    dq  = J' * ((J*J' + IK_LAMBDA^2 * eye(3)) \ err);        % damped LS
    q_ik = q_ik + dq;
    q_ik = max(Q_MIN(:), min(Q_MAX(:), q_ik));                % clamp
end

if ~ik_converged
    fprintf('[IK] WARNING: max iterations reached | residual = %.2e m\n', ...
            norm(TARGET_XYZ - fk_ur5e(q_ik, DH_D, DH_A, DH_ALPHA) * [0;0;0;1] ));
end

q_target = q_ik(:)';    % row vector for the rest of the code

T_check = fk_ur5e(q_target(:), DH_D, DH_A, DH_ALPHA);
fprintf('[IK] FK check at solution: [%.4f  %.4f  %.4f] m\n', ...
        T_check(1,4), T_check(2,4), T_check(3,4));
fprintf('[IK] Target joint angles  : '); fprintf('%.4f  ', q_target); fprintf('\n\n');

% =========================================================================
%  STEP 2 — MINIMUM-TIME CONTROL LOOP
% =========================================================================
% For each joint independently the optimal policy on the double integrator
%   q'' = u,   |u| <= A_MAX,  |q'| <= V_MAX
% is bang-bang with switching surface  S = e'|e'|/(2·A_MAX) + e
% where  e = q_target - q,  e' = -q'.
%
% Expressed as an instantaneous velocity reference:
%   v*(e) = sign(e) · min(V_MAX,  sqrt(2·A_MAX·|e|))
%
% This is the velocity the joint MUST have at position error e to coast to
% a stop exactly at the target under maximum deceleration — i.e., it rides
% the switching curve.  When far away (v* would exceed V_MAX), the joint
% simply runs at V_MAX (the "bang" phase).

q_prev    = q_now;
q_dot_est = zeros(1, N_JOINTS);   % velocity estimated by finite difference
reached   = false;
t_start   = 0;   % will store simulation time at first step

step_count = 0;

while wb_robot_step(TIME_STEP) ~= -1

    dt = TIME_STEP * 1e-3;   % seconds
    step_count = step_count + 1;

    % ── Read sensors ──────────────────────────────────────────────────────
    for k = 1:N_JOINTS
        q_now(k) = wb_position_sensor_get_value(sensors(k));
    end

    % ── Estimate joint velocities (central / backward difference) ─────────
    q_dot_est = (q_now - q_prev) / dt;
    q_prev    = q_now;

    % ── Joint-space error ─────────────────────────────────────────────────
    e      = q_target - q_now;          % position error per joint
    e_norm = norm(e);
    v_norm = norm(q_dot_est);

    % ── Convergence check ─────────────────────────────────────────────────
    if e_norm < JOINT_TOL && v_norm < VEL_TOL
        if ~reached
            fprintf('[CTRL] *** TARGET REACHED ***\n');
            fprintf('       Joint error : %.5f rad\n', e_norm);
            fprintf('       Velocity    : %.5f rad/s\n', v_norm);
            fprintf('       Steps taken : %d  (%.3f s)\n', ...
                    step_count, step_count * dt);
            reached = true;
        end
        % Hold: switch back to position control at exact target
        for k = 1:N_JOINTS
            wb_motor_set_position(motors(k), q_target(k));
        end
        continue;
    end

    reached = false;

    % ── Bang-bang velocity command (Pontryagin optimal) ───────────────────
    for k = 1:N_JOINTS
        ek  =  e(k);                % position error (scalar)
        ek_dot = -q_dot_est(k);     % error velocity = -joint velocity

        % Switching surface value
        S = ek_dot * abs(ek_dot) / (2 * A_MAX) + ek;

        % Optimal velocity on the switching / deceleration curve
        v_decel = sign(ek) * sqrt(2 * A_MAX * abs(ek));

        if abs(ek) < JOINT_TOL
            v_cmd = 0;
        elseif abs(v_decel) >= V_MAX
            % Far from target — full bang (saturated velocity)
            v_cmd = sign(S) * V_MAX;
        else
            % On or near switching curve — ride deceleration arc
            v_cmd = v_decel;
        end

        % Hard clamp to motor limits
        v_cmd = max(-V_MAX, min(V_MAX, v_cmd));
        wb_motor_set_velocity(motors(k), v_cmd);
    end

    % ── Diagnostic print (every 10 steps to keep console readable) ────────
    if mod(step_count, 10) == 0
        fprintf('[t=%5.2fs] e_norm=%.4f | q=[', step_count*dt, e_norm);
        fprintf('%6.3f ', q_now);
        fprintf('] | v=[');
        fprintf('%5.2f ', q_dot_est);
        fprintf(']\n');
    end
end

% =========================================================================
%  LOCAL FUNCTIONS
% =========================================================================

function T = fk_ur5e(q, d, a, alpha)
% Full forward kinematics using standard DH matrices.
% q     — 6×1 joint angles (rad)
% Returns 4×4 homogeneous transform T_0_6.
    T = eye(4);
    for i = 1:6
        ct = cos(q(i));  st = sin(q(i));
        ca = cos(alpha(i)); sa = sin(alpha(i));
        Ti = [ct, -st*ca,  st*sa,  a(i)*ct;
              st,  ct*ca, -ct*sa,  a(i)*st;
               0,     sa,     ca,     d(i);
               0,      0,      0,        1];
        T = T * Ti;
    end
end


function J = jacobian_pos(q, d, a, alpha)
% Geometric Jacobian — position rows only (3×6).
% Revolute joints: J_i = z_{i-1} × (p_e - p_{i-1})
    T = eye(4);
    origins = zeros(3, 7);   % p_0 through p_6
    z_axes  = zeros(3, 7);
    origins(:,1) = [0;0;0];
    z_axes(:,1)  = [0;0;1];

    for i = 1:6
        ct = cos(q(i));  st = sin(q(i));
        ca = cos(alpha(i)); sa = sin(alpha(i));
        Ti = [ct, -st*ca,  st*sa,  a(i)*ct;
              st,  ct*ca, -ct*sa,  a(i)*st;
               0,     sa,     ca,     d(i);
               0,      0,      0,        1];
        T = T * Ti;
        origins(:, i+1) = T(1:3, 4);
        z_axes(:,  i+1) = T(1:3, 3);
    end

    p_e = origins(:, 7);
    J   = zeros(3, 6);
    for i = 1:6
        J(:, i) = cross(z_axes(:, i), p_e - origins(:, i));
    end
end