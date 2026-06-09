//Header Files
#include <webots/distance_sensor.h>
#include <webots/motor.h>
#include <webots/position_sensor.h>
#include <webots/robot.h>
#include <webots/camera.h>
#include <webots/camera_recognition_object.h>

#include <stdio.h>
#include <math.h>

#define TIME_STEP 32
#define EPSILON 0.05
#define DISTANCE_THRESHOLD 100  // Seuil de détection

// 5 Cases for switch statement
enum State { WAITING, GRASPING, ROTATING, RELEASING, ROTATING_BACK };

int main(int argc, char **argv) {
  wb_robot_init();
  int counter = 0, i = 0;
  int state = WAITING;
  const double target_positions[] = {-1.88, -2.14, -2.38, -1.51};
  const double target_positions1[] = {-1.88, 2.14, -2.38, -1.51};
  const double target_positions2[] = {-1.88, -1.14, -2.38, -1.51};
 
  double speed = 1.0;

  if (argc == 2)
    sscanf(argv[1], "%lf", &speed);

  // Gripper internal motors
  WbDeviceTag hand_motors[3];
  hand_motors[0] = wb_robot_get_device("finger_1_joint_1");
  hand_motors[1] = wb_robot_get_device("finger_2_joint_1");
  hand_motors[2] = wb_robot_get_device("finger_middle_joint_1");
 
  // Position sensors for gripper
  WbDeviceTag hand_sensors[3];
  hand_sensors[0] = wb_robot_get_device("finger_1_joint_1_sensor");
  hand_sensors[1] = wb_robot_get_device("finger_2_joint_1_sensor");
  hand_sensors[2] = wb_robot_get_device("finger_middle_joint_1_sensor");
 
  // Vérifier que les moteurs de la pince sont bien trouvés
  for (i = 0; i < 3; i++) {
    if (hand_motors[i] == 0) {
      printf("ERREUR: Moteur de pince %d non trouvé!\n", i);
    } else {
      printf("Moteur pince %d trouvé\n", i);
    }
    if (hand_sensors[i] != 0) {
      wb_position_sensor_enable(hand_sensors[i], TIME_STEP);
    }
  }
 
  //ur5e
  WbDeviceTag ur_motors[4];
  ur_motors[0] = wb_robot_get_device("shoulder_lift_joint");
  ur_motors[1] = wb_robot_get_device("elbow_joint");
  ur_motors[2] = wb_robot_get_device("wrist_1_joint");
  ur_motors[3] = wb_robot_get_device("wrist_2_joint");
 
  //Camera
  WbDeviceTag camera = wb_robot_get_device("camera");
  if (camera == 0) {
    printf("Error: Camera device not found!\n");
    return 1;
  }
  printf("Camera trouvée\n");
 
  wb_camera_enable(camera, TIME_STEP);
  wb_camera_recognition_enable(camera, TIME_STEP);
 
  // Allow camera to initialize
  for (int wait = 0; wait < 10; wait++) {
    wb_robot_step(TIME_STEP);
  }
 
  double a = 0, b = 0, c = 0;
  int object_detected = 0;
 
  // Initial the rotational motor speed
  for (i = 0; i < 4; ++i)
    wb_motor_set_velocity(ur_motors[i], speed);
   
  // === CAPTEUR DE DISTANCE ===
  WbDeviceTag distance_sensor = wb_robot_get_device("distance sensor");
  if (distance_sensor == 0) {
    distance_sensor = wb_robot_get_device("distance_sensor");
  }
  if (distance_sensor == 0) {
    distance_sensor = wb_robot_get_device("DistanceSensor");
  }
 
  if (distance_sensor != 0) {
    printf("Capteur de distance trouvé! Activation...\n");
    wb_distance_sensor_enable(distance_sensor, TIME_STEP);
  } else {
    printf("ATTENTION: Aucun capteur de distance trouvé!\n");
  }

  // Defining the position sensor for UR5e
  WbDeviceTag position_sensor = wb_robot_get_device("wrist_1_joint_sensor");
  if (position_sensor != 0) {
    wb_position_sensor_enable(position_sensor, TIME_STEP);
    printf("Capteur de position trouvé\n");
  } else {
    printf("ERREUR: Capteur de position non trouvé!\n");
  }
 
  // OUVERTURE DE LA PINCE AU DÉMARRAGE
  printf("\n=== OUVERTURE DE LA PINCE ===\n");
  for (i = 0; i < 3; ++i) {
    if (hand_motors[i] != 0) {
      double min_pos = wb_motor_get_min_position(hand_motors[i]);
      double max_pos = wb_motor_get_max_position(hand_motors[i]);
      printf("Moteur %d: min=%f, max=%f\n", i, min_pos, max_pos);
      wb_motor_set_position(hand_motors[i], min_pos);
      wb_motor_set_velocity(hand_motors[i], 1.0);
    }
  }
 
  // Attendre que la pince s'ouvre complètement
  for (int wait = 0; wait < 20; wait++) {
    wb_robot_step(TIME_STEP);
  }
 
  printf("\n=== Robot initialisé ===\n");
  printf("Pince ouverte, en attente de détection d'objets...\n");
  printf("Seuil de détection: valeur capteur > %d\n\n", DISTANCE_THRESHOLD);
 
  int step_counter = 0;
 
  while (wb_robot_step(TIME_STEP) != -1) {
    int number_of_objects = wb_camera_recognition_get_number_of_objects(camera);
   
    object_detected = 0;
   
    // Lire la valeur du capteur de distance
    double distance_value = 0;
    if (distance_sensor != 0) {
      distance_value = wb_distance_sensor_get_value(distance_sensor);
    }
   
    // Afficher la valeur du capteur périodiquement
    if (step_counter % 10 == 0) {
      printf("Capteur distance: %.2f", distance_value);
      if (distance_value > DISTANCE_THRESHOLD) {
        printf(" >>> OBJET DÉTECTÉ PAR CAPTEUR !");
      }
      printf("\n");
    }
   
    // Get camera objects
    if (number_of_objects > 0) {
      const WbCameraRecognitionObject *objects = wb_camera_recognition_get_objects(camera);
     
      for (i = 0; i < number_of_objects; ++i) {
        if (objects[i].number_of_colors > 0) {
          a = objects[i].colors[0];
          b = objects[i].colors[1];
          c = objects[i].colors[2];
          object_detected = 1;
          printf("\n>>> OBJET DÉTECTÉ PAR CAMÉRA ! <<<\n");
          printf("Couleur: R=%.3f G=%.3f B=%.3f\n", a, b, c);
        }
      }
    }
   
    // Switch cases for the different states of the arm
    if (counter <= 0) {
      switch (state) {
        case WAITING:
          // Afficher l'état périodiquement
          if (step_counter % 30 == 0) {
            printf("WAITING - Capteur: %.2f, Caméra: %s\n",
                   distance_value, object_detected ? "OBJET" : "rien");
          }
         
          // Vérifier si un objet est détecté par le CAPTEUR DE DISTANCE (valeur > seuil)
          if (distance_value < 500 || object_detected) {
            state = GRASPING;
            counter = 8;
            printf("\n========================================\n");
            printf("=== OBJET DÉTECTÉ ! DÉBUT DE LA SAISIE ===\n");
            if (distance_value > DISTANCE_THRESHOLD) {
              printf("Détection par: CAPTEUR DE DISTANCE (%.2f)\n", distance_value);
            }
            if (object_detected) {
              printf("Détection par: CAMÉRA\n");
            }
            printf("Fermeture de la pince pour saisir...\n");
            printf("========================================\n\n");
           
            for (i = 0; i < 3; ++i) {
              if (hand_motors[i] != 0) {
                double min_pos = wb_motor_get_min_position(hand_motors[i]);
                double max_pos = wb_motor_get_max_position(hand_motors[i]);
                double target = 0.85;
                if (target > max_pos) target = max_pos;
                if (target < min_pos) target = min_pos;
                wb_motor_set_position(hand_motors[i], target);
                wb_motor_set_velocity(hand_motors[i], 1.0);
              }
            }
          }
          break;
         
        case GRASPING:
          printf("\n=== DÉPLACEMENT DU BRAS ===\n");
          printf("Couleur détectée: (%.3f, %.3f, %.3f)\n", a, b, c);
         
          if (object_detected && fabs(a - 0.666667) < EPSILON &&
              fabs(b - 1.000000) < EPSILON && fabs(c - 0.000000) < EPSILON) {
            printf(">>> OBJET VERT - Cible 1\n");
            for (i = 0; i < 4; ++i)
               wb_motor_set_position(ur_motors[i], target_positions1[i]);
          }
          else if (object_detected && fabs(a - 1.000000) < EPSILON &&
                   fabs(b - 0.000000) < EPSILON && fabs(c - 0.000000) < EPSILON) {
            printf(">>> OBJET ROUGE - Cible 2\n");
            for (i = 0; i < 4; ++i)
                wb_motor_set_position(ur_motors[i], target_positions2[i]);
          }
          else {
            printf(">>> Couleur non spécifique - Mouvement par défaut\n");
            for (i = 0; i < 4; ++i)
                wb_motor_set_position(ur_motors[i], target_positions[i]);
          }
         
          printf("Rotation du bras...\n");
          state = ROTATING;
          break;
         
        case ROTATING:
          if (position_sensor != 0 && wb_position_sensor_get_value(position_sensor) < -2.3) {
            counter = 8;
            printf("\n=== RELÂCHEMENT ===\n");
            state = RELEASING;
            for (i = 0; i < 3; ++i) {
              if (hand_motors[i] != 0) {
                double min_pos = wb_motor_get_min_position(hand_motors[i]);
                wb_motor_set_position(hand_motors[i], min_pos);
              }
            }
          }
          break;
         
        case RELEASING:
          printf("\n=== RETOUR ===\n");
          for (i = 0; i < 4; ++i)
            wb_motor_set_position(ur_motors[i], 0.0);
          state = ROTATING_BACK;
          break;
         
        case ROTATING_BACK:
          if (position_sensor != 0 && wb_position_sensor_get_value(position_sensor) > -0.1) {
            state = WAITING;
            printf("\n=== PRÊT ===\n");
            for (i = 0; i < 3; ++i) {
              if (hand_motors[i] != 0) {
                double min_pos = wb_motor_get_min_position(hand_motors[i]);
                wb_motor_set_position(hand_motors[i], min_pos);
              }
            }
          }
          break;
      }
    }
    counter--;
    step_counter++;
  };

  wb_robot_cleanup();
  return 0;
}