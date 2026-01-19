#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <sstream>
#include <string>
#include <chrono>
#include <iomanip>
#include <memory>
#include <limits>
#include <queue>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// =============== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ДЛЯ ФОРМАТИРОВАНИЯ ===============
class ConsoleFormatter {
public:
    static void printHeader(const std::string& title) {
        std::cout << "\n================================================================================\n";
        std::cout << "                       " << title << "\n";
        std::cout << "================================================================================\n";
    }
    
    static void printSection(const std::string& title) {
        std::cout << "\n==== " << title << " " << std::string(60 - title.length(), '=') << "\n";
    }
    
    static void printSubsection(const std::string& title) {
        std::cout << "\n  -- " << title << " " << std::string(57 - title.length(), '-') << "\n";
    }
    
    static void endSection() {
        std::cout << "  " << std::string(70, '-') << "\n";
    }
    
    static void printRow(const std::string& label, double value, const std::string& unit, int precision = 6) {
        std::cout << "  " << std::left << std::setw(30) << label 
                  << " : " << std::right << std::setw(20) << std::fixed << std::setprecision(precision) << value
                  << " " << std::left << std::setw(10) << unit << "\n";
    }
    
    static void printRowStr(const std::string& label, const std::string& value, const std::string& unit = "") {
        std::cout << "  " << std::left << std::setw(30) << label 
                  << " : " << std::right << std::setw(20) << value
                  << " " << std::left << std::setw(10) << unit << "\n";
    }
    
    static void printProgressBar(int percentage, int width = 50) {
        int pos = width * percentage / 100;
        std::cout << "\r  [";
        for (int i = 0; i < width; ++i) {
            if (i < pos) std::cout << "#";
            else if (i == pos) std::cout << ">";
            else std::cout << " ";
        }
        std::cout << "] " << std::setw(3) << percentage << "%" << std::flush;
    }
};

// =============== МАТЕМАТИЧЕСКИЕ УТИЛИТЫ ===============
class MathUtils {
public:
    static double deg2rad(double deg) { return deg * M_PI / 180.0; }
    static double rad2deg(double rad) { return rad * 180.0 / M_PI; }
    
    static void normalizeQuaternion(double& q0, double& q1, double& q2, double& q3) {
        double norm = sqrt(q0*q0 + q1*q1 + q2*q2 + q3*q3);
        if (norm > 0) {
            q0 /= norm;
            q1 /= norm;
            q2 /= norm;
            q3 /= norm;
        }
    }
    
    static void quaternionToEuler(double q0, double q1, double q2, double q3,
                                 double& roll, double& pitch, double& yaw) {
        // Крен (x-ось)
        double sinr_cosp = 2.0 * (q0 * q1 + q2 * q3);
        double cosr_cosp = 1.0 - 2.0 * (q1 * q1 + q2 * q2);
        roll = atan2(sinr_cosp, cosr_cosp);
        
        // Тангаж (y-ось)
        double sinp = 2.0 * (q0 * q2 - q3 * q1);
        if (fabs(sinp) >= 1.0)
            pitch = copysign(M_PI / 2.0, sinp);
        else
            pitch = asin(sinp);
        
        // Рыскание (z-ось)
        double siny_cosp = 2.0 * (q0 * q3 + q1 * q2);
        double cosy_cosp = 1.0 - 2.0 * (q2 * q2 + q3 * q3);
        yaw = atan2(siny_cosp, cosy_cosp);
    }
    
    static void eulerToQuaternion(double roll, double pitch, double yaw,
                                 double& q0, double& q1, double& q2, double& q3) {
        double cy = cos(yaw * 0.5);
        double sy = sin(yaw * 0.5);
        double cp = cos(pitch * 0.5);
        double sp = sin(pitch * 0.5);
        double cr = cos(roll * 0.5);
        double sr = sin(roll * 0.5);
        
        q0 = cr * cp * cy + sr * sp * sy;
        q1 = sr * cp * cy - cr * sp * sy;
        q2 = cr * sp * cy + sr * cp * sy;
        q3 = cr * cp * sy - sr * sp * cy;
        
        normalizeQuaternion(q0, q1, q2, q3);
    }
};

// =============== СТРУКТУРЫ ДАННЫХ ===============
struct IMUData {
    int cnt;
    double t;
    double acc_x, acc_y, acc_z;  
    double gyr_x, gyr_y, gyr_z;  
    double roll, pitch, yaw;    
    double temp;
};

struct FilteredData {
    double timestamp;
    double pitch, roll, yaw;           
    double velocity_x, velocity_y, velocity_z; 
    double position_x, position_y, position_z;  
    
    // Для сравнения фильтров
    struct {
        double pitch, roll, yaw;
        double vel_x, vel_y, vel_z;
        double pos_x, pos_y, pos_z;
    } kalman, mahony;
};

// =============== ДЕТЕКТОР СТАТИЧНОСТИ (ZUPT) ===============
class StaticDetector {
private:
    std::queue<double> acc_magnitudes;
    std::queue<double> gyro_magnitudes;
    const int window_size = 50;
    const double acc_variance_threshold = 0.0005;  
    const double gyro_variance_threshold = 0.005;  
    
public:
    bool isStatic(const IMUData& data) {
        // Вычисляем магнитуды
        double acc_mag = sqrt(data.acc_x*data.acc_x + data.acc_y*data.acc_y + data.acc_z*data.acc_z);
        double gyro_mag = sqrt(data.gyr_x*data.gyr_x + data.gyr_y*data.gyr_y + data.gyr_z*data.gyr_z);
        
        // Добавляем в окно
        acc_magnitudes.push(acc_mag);
        gyro_magnitudes.push(gyro_mag);
        
        if (acc_magnitudes.size() > window_size) {
            acc_magnitudes.pop();
            gyro_magnitudes.pop();
        }
        
        // Нужно минимум половина окна для анализа
        if (acc_magnitudes.size() < window_size/2) {
            return false;
        }
        
        // Вычисляем статистику
        double acc_mean = 0, acc_var = 0;
        double gyro_mean = 0, gyro_var = 0;
        
        std::queue<double> temp_acc = acc_magnitudes;
        std::queue<double> temp_gyro = gyro_magnitudes;
        
        while (!temp_acc.empty()) {
            acc_mean += temp_acc.front();
            gyro_mean += temp_gyro.front();
            temp_acc.pop();
            temp_gyro.pop();
        }
        
        int n = acc_magnitudes.size();
        acc_mean /= n;
        gyro_mean /= n;
        
        temp_acc = acc_magnitudes;
        temp_gyro = gyro_magnitudes;
        
        while (!temp_acc.empty()) {
            double diff = temp_acc.front() - acc_mean;
            acc_var += diff * diff;
            diff = temp_gyro.front() - gyro_mean;
            gyro_var += diff * diff;
            temp_acc.pop();
            temp_gyro.pop();
        }
        
        acc_var /= n;
        gyro_var /= n;
        
        // Проверяем условия статичности
        bool is_acc_static = (fabs(acc_mean - 1.0) < 0.05) && (acc_var < acc_variance_threshold);
        bool is_gyro_static = (gyro_mean < 0.5) && (gyro_var < gyro_variance_threshold);
        
        return is_acc_static && is_gyro_static;
    }
    
    void reset() {
        while (!acc_magnitudes.empty()) acc_magnitudes.pop();
        while (!gyro_magnitudes.empty()) gyro_magnitudes.pop();
    }
};

// =============== БАЗОВЫЙ КЛАСС ФИЛЬТРА ===============
class IMUFilterBase {
protected:
    const double GRAVITY = 9.80665;
    StaticDetector static_detector;
    
    // Состояние для интеграции
    double vel_x = 0, vel_y = 0, vel_z = 0;
    double pos_x = 0, pos_y = 0, pos_z = 0;
    double last_time = 0;
    
    // Компенсация дрейфа
    double acc_drift_x = 0, acc_drift_y = 0, acc_drift_z = 0;
    const double DRIFT_ALPHA = 0.0001;
    
    // Статистика для компенсации
    int static_counter = 0;
    const int STATIC_RESET_THRESHOLD = 100;
    
public:
    virtual void initialize(const IMUData& initialData) = 0;
    virtual void update(const IMUData& data, double dt) = 0;
    virtual FilteredData getFilteredData() = 0;
    virtual void reset() = 0;
    virtual std::string getName() const = 0;
    virtual ~IMUFilterBase() = default;
    
    // Вычисление линейного ускорения, скорости и положения
    void computeVelocityPosition(const IMUData& data, double dt,
                                double pitch_rad, double roll_rad, double yaw_rad) {
        if (dt <= 0 || dt > 0.1) dt = 0.001;
        
        // 1. Ускорение в связанной СК (в g)
        double ax = data.acc_x;
        double ay = data.acc_y;
        double az = data.acc_z;
        
        // 2. Матрица поворота из связанной СК в мировую (ZYX последовательность)
        double cy = cos(yaw_rad);
        double sy = sin(yaw_rad);
        double cp = cos(pitch_rad);
        double sp = sin(pitch_rad);
        double cr = cos(roll_rad);
        double sr = sin(roll_rad);
        
        // R_body_to_world
        double R[3][3] = {
            {cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr},
            {sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr},
            {-sp,   cp*sr,            cp*cr}
        };
        
        // 3. Гравитация в мировой СК (Z вверх)
        double gravity_world[3] = {0, 0, -GRAVITY};
        
        // 4. Гравитация в связанной СК (транспонирование матрицы)
        double gravity_body[3] = {0, 0, 0};
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                gravity_body[i] += R[j][i] * gravity_world[j]; 
            }
        }
        
        // 5. Линейное ускорение в связанной СК (в м/с²)
        double linear_acc_body[3];
        linear_acc_body[0] = ax * GRAVITY - gravity_body[0];
        linear_acc_body[1] = ay * GRAVITY - gravity_body[1];
        linear_acc_body[2] = az * GRAVITY - gravity_body[2];
        
        // 6. Компенсация дрейфа ускорения (только при статичности)
        if (static_detector.isStatic(data)) {
            acc_drift_x = (1.0 - DRIFT_ALPHA) * acc_drift_x + DRIFT_ALPHA * linear_acc_body[0];
            acc_drift_y = (1.0 - DRIFT_ALPHA) * acc_drift_y + DRIFT_ALPHA * linear_acc_body[1];
            acc_drift_z = (1.0 - DRIFT_ALPHA) * acc_drift_z + DRIFT_ALPHA * linear_acc_body[2];
            
            static_counter++;
            if (static_counter > STATIC_RESET_THRESHOLD) {
                // Сброс дрейфа
                acc_drift_x = acc_drift_y = acc_drift_z = 0;
                static_counter = 0;
            }
        } else {
            static_counter = 0;
        }
        
        // 7. Вычитаем дрейф
        linear_acc_body[0] -= acc_drift_x;
        linear_acc_body[1] -= acc_drift_y;
        linear_acc_body[2] -= acc_drift_z;
        
        // 8. Преобразование в мировую СК
        double linear_acc_world[3] = {0, 0, 0};
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                linear_acc_world[i] += R[i][j] * linear_acc_body[j];
            }
        }
        
        // 9. Интеграция скорости (трапециевидный метод)
        static double last_acc_x = 0, last_acc_y = 0, last_acc_z = 0;
        
        vel_x += (last_acc_x + linear_acc_world[0]) * 0.5 * dt;
        vel_y += (last_acc_y + linear_acc_world[1]) * 0.5 * dt;
        vel_z += (last_acc_z + linear_acc_world[2]) * 0.5 * dt;
        
        last_acc_x = linear_acc_world[0];
        last_acc_y = linear_acc_world[1];
        last_acc_z = linear_acc_world[2];
        
        // 10. Zero-velocity update при длительной статичности
        if (static_detector.isStatic(data)) {
            // Плавный сброс скорости
            vel_x *= 0.95;
            vel_y *= 0.95;
            vel_z *= 0.95;
            
            // Сброс небольших смещений позиции
            if (fabs(pos_x) < 10.0) pos_x *= 0.99;
            if (fabs(pos_y) < 10.0) pos_y *= 0.99;
            if (fabs(pos_z) < 10.0) pos_z *= 0.99;
        }
        
        // 11. Интеграция положения
        pos_x += vel_x * dt + 0.5 * linear_acc_world[0] * dt * dt;
        pos_y += vel_y * dt + 0.5 * linear_acc_world[1] * dt * dt;
        pos_z += vel_z * dt + 0.5 * linear_acc_world[2] * dt * dt;
        
        last_time = data.t;
    }
    
    void resetVelocityPosition() {
        vel_x = vel_y = vel_z = 0;
        pos_x = pos_y = pos_z = 0;
        last_time = 0;
        acc_drift_x = acc_drift_y = acc_drift_z = 0;
        static_counter = 0;
        static_detector.reset();
    }
};

// =============== УЛУЧШЕННЫЙ ФИЛЬТР КАЛМАНА ===============
class ImprovedKalmanFilter : public IMUFilterBase {
private:
    // Фильтры для каждого угла
    struct AngleKalman {
        double angle;      
        double bias;      
        double P[2][2];    
        double Q_angle;    
        double Q_bias;     
        double R_angle;    
        
        AngleKalman(double q_angle = 0.001, double q_bias = 0.003, double r_angle = 0.03) 
            : angle(0), bias(0), Q_angle(q_angle), Q_bias(q_bias), R_angle(r_angle) {
            P[0][0] = 0.0;
            P[0][1] = 0.0;
            P[1][0] = 0.0;
            P[1][1] = 0.0;
        }
        
        void update(double measured_angle, double gyro_rate, double dt) {
            // 1. Предсказание
            angle += (gyro_rate - bias) * dt;
            bias += 0.0; 
            
            // Обновление ковариации
            P[0][0] += dt * (dt * P[1][1] - P[0][1] - P[1][0] + Q_angle);
            P[0][1] -= dt * P[1][1];
            P[1][0] -= dt * P[1][1];
            P[1][1] += Q_bias * dt;
            
            // 2. Коррекция
            double y = measured_angle - angle;
            double S = P[0][0] + R_angle;
            double K[2];
            K[0] = P[0][0] / S;
            K[1] = P[1][0] / S;
            
            // Обновление состояния
            angle += K[0] * y;
            bias += K[1] * y;
            
            // Обновление ковариации
            double P00_temp = P[0][0];
            double P01_temp = P[0][1];
            
            P[0][0] -= K[0] * P00_temp;
            P[0][1] -= K[0] * P01_temp;
            P[1][0] -= K[1] * P00_temp;
            P[1][1] -= K[1] * P01_temp;
            
            // Нормализация угла
            while (angle > M_PI) angle -= 2 * M_PI;
            while (angle < -M_PI) angle += 2 * M_PI;
        }
        
        void reset() {
            angle = 0;
            bias = 0;
            P[0][0] = 0.0;
            P[0][1] = 0.0;
            P[1][0] = 0.0;
            P[1][1] = 0.0;
        }
    };
    
    AngleKalman kalman_pitch, kalman_roll;
    double yaw_rad;
    double pitch_rad, roll_rad;
    bool initialized;
    
public:
    ImprovedKalmanFilter() 
        : kalman_pitch(0.001, 0.003, 0.1), 
          kalman_roll(0.001, 0.003, 0.1) {
        reset();
    }
    
    void initialize(const IMUData& initialData) override {
        // Инициализация из начальных данных
        pitch_rad = MathUtils::deg2rad(initialData.pitch);
        roll_rad = MathUtils::deg2rad(initialData.roll);
        yaw_rad = MathUtils::deg2rad(initialData.yaw);
        
        kalman_pitch.angle = pitch_rad;
        kalman_roll.angle = roll_rad;
        
        resetVelocityPosition();
        initialized = true;
        
        // Несколько итераций для стабилизации
        for (int i = 0; i < 10; i++) {
            update(initialData, 0.001);
        }
    }
    
    void update(const IMUData& data, double dt) override {
        if (!initialized || dt <= 0) return;
        
        // Угловые скорости
        double gx = MathUtils::deg2rad(data.gyr_x);
        double gy = MathUtils::deg2rad(data.gyr_y);
        double gz = MathUtils::deg2rad(data.gyr_z);
        
        // Углы из акселерометра (только pitch и roll)
        double acc_pitch = atan2(-data.acc_x, 
                                sqrt(data.acc_y*data.acc_y + data.acc_z*data.acc_z));
        double acc_roll = atan2(data.acc_y, 
                               sqrt(data.acc_x*data.acc_x + data.acc_z*data.acc_z));
        
        // Обновление фильтров Калмана
        kalman_pitch.update(acc_pitch, gx, dt);
        kalman_roll.update(acc_roll, gy, dt);
        
        // Интеграция рыскания с компенсацией дрейфа
        static double yaw_bias = 0;
        yaw_bias = 0.999 * yaw_bias + 0.001 * gz;
        yaw_rad += (gz - yaw_bias) * dt;
        
        // Получаем отфильтрованные углы
        pitch_rad = kalman_pitch.angle;
        roll_rad = kalman_roll.angle;
        
        // Нормализация углов
        pitch_rad = fmod(pitch_rad + M_PI, 2*M_PI) - M_PI;
        roll_rad = fmod(roll_rad + M_PI, 2*M_PI) - M_PI;
        yaw_rad = fmod(yaw_rad + M_PI, 2*M_PI) - M_PI;
        
        // Ограничение pitch для предотвращения gimbal lock
        const double MAX_PITCH = M_PI/2 - 0.01;
        if (pitch_rad > MAX_PITCH) pitch_rad = MAX_PITCH;
        if (pitch_rad < -MAX_PITCH) pitch_rad = -MAX_PITCH;
        
        // Вычисление скорости и положения
        computeVelocityPosition(data, dt, pitch_rad, roll_rad, yaw_rad);
    }
    
    FilteredData getFilteredData() override {
        FilteredData result;
        result.timestamp = last_time;
        
        result.pitch = MathUtils::rad2deg(pitch_rad);
        result.roll = MathUtils::rad2deg(roll_rad);
        result.yaw = MathUtils::rad2deg(yaw_rad);
        
        result.velocity_x = vel_x;
        result.velocity_y = vel_y;
        result.velocity_z = vel_z;
        result.position_x = pos_x;
        result.position_y = pos_y;
        result.position_z = pos_z;
        
        // Для сравнения
        result.kalman.pitch = result.pitch;
        result.kalman.roll = result.roll;
        result.kalman.yaw = result.yaw;
        result.kalman.vel_x = result.velocity_x;
        result.kalman.vel_y = result.velocity_y;
        result.kalman.vel_z = result.velocity_z;
        result.kalman.pos_x = result.position_x;
        result.kalman.pos_y = result.position_y;
        result.kalman.pos_z = result.position_z;
        
        return result;
    }
    
    void reset() override {
        pitch_rad = roll_rad = yaw_rad = 0;
        kalman_pitch.reset();
        kalman_roll.reset();
        initialized = false;
        resetVelocityPosition();
    }
    
    std::string getName() const override {
        return "Improved Kalman Filter";
    }
};

// =============== УЛУЧШЕННЫЙ ФИЛЬТР MAHONY ===============
class ImprovedMahonyFilter : public IMUFilterBase {
private:
    // Кватернион ориентации
    double q0, q1, q2, q3;
    
    // Параметры фильтра
    double kp;        
    double ki;       
    double integralFBx, integralFBy, integralFBz;  
    
    // Углы
    double pitch_rad, roll_rad, yaw_rad;
    bool initialized;
    
    // Компенсация дрейфа
    double gyro_bias_x, gyro_bias_y, gyro_bias_z;
    double acc_bias_x, acc_bias_y, acc_bias_z;
    
    // Статистика для компенсации
    double static_yaw_start;
    int static_counter;
    bool is_in_static_mode;
    
    // Вспомогательные переменные для коррекции
    double gravity_magnitude;
    int gravity_update_counter;
    
public:
    ImprovedMahonyFilter(double kp_val = 0.5, double ki_val = 0.001) 
        : kp(kp_val), ki(ki_val) {
        reset();
    }
    
    void initialize(const IMUData& initialData) override {
        // Инициализация кватерниона из углов Эйлера
        MathUtils::eulerToQuaternion(MathUtils::deg2rad(initialData.roll),
                                     MathUtils::deg2rad(initialData.pitch),
                                     MathUtils::deg2rad(initialData.yaw),
                                     q0, q1, q2, q3);
        
        // Инициализация смещений
        integralFBx = integralFBy = integralFBz = 0;
        gyro_bias_x = gyro_bias_y = gyro_bias_z = 0;
        acc_bias_x = acc_bias_y = acc_bias_z = 0;
        
        static_yaw_start = MathUtils::deg2rad(initialData.yaw);
        static_counter = 0;
        is_in_static_mode = true;
        gravity_magnitude = 1.0;
        gravity_update_counter = 0;
        
        resetVelocityPosition();
        initialized = true;
        
        ConsoleFormatter::printSubsection("MAHONY FILTER INIT");
        ConsoleFormatter::printRow("Initial pitch", MathUtils::rad2deg(pitch_rad), "deg", 3);
        ConsoleFormatter::printRow("Initial roll", MathUtils::rad2deg(roll_rad), "deg", 3);
        ConsoleFormatter::printRow("Initial yaw", MathUtils::rad2deg(yaw_rad), "deg", 3);
        ConsoleFormatter::endSection();
    }
    
    void update(const IMUData& data, double dt) override {
        if (!initialized || dt <= 0) return;
        
        // Проверка статичности
        bool is_static = static_detector.isStatic(data);
        
        if (is_static) {
            static_counter++;
            if (static_counter > 1000 && !is_in_static_mode) {
                is_in_static_mode = true;
                // Сохраняем текущий рыскание при переходе в статический режим
                static_yaw_start = yaw_rad;
            }
        } else {
            static_counter = 0;
            is_in_static_mode = false;
        }
        
        // Нормализация измерений акселерометра с компенсацией смещения
        double ax = data.acc_x - acc_bias_x;
        double ay = data.acc_y - acc_bias_y;
        double az = data.acc_z - acc_bias_z;
        
        // Калибровка величины гравитации
        if (is_static && gravity_update_counter < 1000) {
            double current_magnitude = sqrt(ax*ax + ay*ay + az*az);
            gravity_magnitude = 0.999 * gravity_magnitude + 0.001 * current_magnitude;
            gravity_update_counter++;
            
            // Обновление смещений акселерометра
            acc_bias_x = 0.9999 * acc_bias_x + 0.0001 * data.acc_x;
            acc_bias_y = 0.9999 * acc_bias_y + 0.0001 * data.acc_y;
            acc_bias_z = 0.9999 * acc_bias_z + 0.0001 * (data.acc_z + 1.0); // +1g для Z
        }
        
        // Нормализация с учетом калиброванной гравитации
        double norm_a = sqrt(ax*ax + ay*ay + az*az);
        if (norm_a > 0 && gravity_magnitude > 0) {
            ax = ax / gravity_magnitude;
            ay = ay / gravity_magnitude;
            az = az / gravity_magnitude;
        }
        
        // Угловые скорости с компенсацией смещения
        double gx = MathUtils::deg2rad(data.gyr_x) - gyro_bias_x;
        double gy = MathUtils::deg2rad(data.gyr_y) - gyro_bias_y;
        double gz = MathUtils::deg2rad(data.gyr_z) - gyro_bias_z;
        
        // Ожидаемое направление гравитации в системе координат датчика
        double vx = 2.0 * (q1 * q3 - q0 * q2);
        double vy = 2.0 * (q0 * q1 + q2 * q3);
        double vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
        
        // Ошибка - векторное произведение между измеренным и расчетным направлением гравитации
        double ex = (ay * vz - az * vy);
        double ey = (az * vx - ax * vz);
        double ez = (ax * vy - ay * vx);
        
        // В статическом режиме усиливаем коррекцию по акселерометру
        double kp_current = kp;
        double ki_current = ki;
        
        if (is_static) {
            // Усиленная коррекция в статике
            kp_current = kp * 2.0;
            ki_current = ki * 0.5; // Уменьшаем интегральную компоненту
            
            // Медленная коррекция рыскания к начальному значению
            double yaw_error = static_yaw_start - yaw_rad;
            gz += 0.0001 * yaw_error / dt;
            
            // Сброс интегральной ошибки при длительной статике
            if (static_counter % 1000 == 0) {
                integralFBx *= 0.9;
                integralFBy *= 0.9;
                integralFBz *= 0.9;
            }
        }
        
        // Интегральная ошибка
        integralFBx += ki_current * ex * dt;
        integralFBy += ki_current * ey * dt;
        integralFBz += ki_current * ez * dt;
        
        // Ограничение интегральной ошибки
        double max_integral = 0.1;
        integralFBx = fmin(fmax(integralFBx, -max_integral), max_integral);
        integralFBy = fmin(fmax(integralFBy, -max_integral), max_integral);
        integralFBz = fmin(fmax(integralFBz, -max_integral), max_integral);
        
        // Коррекция гироскопов пропорциональной и интегральной ошибками
        gx += kp_current * ex + integralFBx;
        gy += kp_current * ey + integralFBy;
        gz += kp_current * ez + integralFBz;
        
        // Медленная адаптация смещений гироскопа
        if (is_static) {
            gyro_bias_x = 0.99999 * gyro_bias_x + 0.00001 * MathUtils::deg2rad(data.gyr_x);
            gyro_bias_y = 0.99999 * gyro_bias_y + 0.00001 * MathUtils::deg2rad(data.gyr_y);
            gyro_bias_z = 0.99999 * gyro_bias_z + 0.00001 * MathUtils::deg2rad(data.gyr_z);
        }
        
        // Применение откорректированных скоростей вращения
        double q0_temp = q0 + 0.5 * dt * (-q1 * gx - q2 * gy - q3 * gz);
        double q1_temp = q1 + 0.5 * dt * (q0 * gx + q2 * gz - q3 * gy);
        double q2_temp = q2 + 0.5 * dt * (q0 * gy - q1 * gz + q3 * gx);
        double q3_temp = q3 + 0.5 * dt * (q0 * gz + q1 * gy - q2 * gx);
        
        q0 = q0_temp;
        q1 = q1_temp;
        q2 = q2_temp;
        q3 = q3_temp;
        
        // Нормализация кватерниона
        MathUtils::normalizeQuaternion(q0, q1, q2, q3);
        
        // Получаем углы Эйлера
        MathUtils::quaternionToEuler(q0, q1, q2, q3, roll_rad, pitch_rad, yaw_rad);
        
        // Дополнительная стабилизация в статическом режиме
        if (is_static) {
            // Коррекция наклона по акселерометру (только pitch и roll)
            double acc_pitch = atan2(-ax, sqrt(ay*ay + az*az));
            double acc_roll = atan2(ay, sqrt(ax*ax + az*az));
            
            // Плавная коррекция (только 1%)
            pitch_rad = 0.99 * pitch_rad + 0.01 * acc_pitch;
            roll_rad = 0.99 * roll_rad + 0.01 * acc_roll;
            
            // Обновляем кватернион из исправленных углов
            MathUtils::eulerToQuaternion(roll_rad, pitch_rad, yaw_rad, q0, q1, q2, q3);
        }
        
        // Ограничение углов
        const double MAX_PITCH = M_PI/2 - 0.01;
        if (pitch_rad > MAX_PITCH) pitch_rad = MAX_PITCH;
        if (pitch_rad < -MAX_PITCH) pitch_rad = -MAX_PITCH;
        
        // Нормализация углов
        pitch_rad = fmod(pitch_rad + M_PI, 2*M_PI) - M_PI;
        roll_rad = fmod(roll_rad + M_PI, 2*M_PI) - M_PI;
        yaw_rad = fmod(yaw_rad + M_PI, 2*M_PI) - M_PI;
        
        // Усиленная компенсация дрейфа скорости и положения в статике
        if (is_static) {
            // Агрессивный сброс скорости
            vel_x *= 0.9;
            vel_y *= 0.9;
            vel_z *= 0.9;
            
            // Сброс небольших смещений позиции
            if (fabs(pos_x) < 0.1) pos_x *= 0.95;
            if (fabs(pos_y) < 0.1) pos_y *= 0.95;
            if (fabs(pos_z) < 0.1) pos_z *= 0.95;
            
            // Принудительный ZUPT (Zero Velocity Update)
            if (static_counter > 500) {
                vel_x = vel_y = vel_z = 0;
                if (static_counter % 1000 == 0) {
                    pos_x = pos_y = pos_z = 0;
                }
            }
        }
        
        // Вычисление скорости и положения
        computeVelocityPosition(data, dt, pitch_rad, roll_rad, yaw_rad);
    }
    
    FilteredData getFilteredData() override {
        FilteredData result;
        result.timestamp = last_time;
        
        result.pitch = MathUtils::rad2deg(pitch_rad);
        result.roll = MathUtils::rad2deg(roll_rad);
        result.yaw = MathUtils::rad2deg(yaw_rad);
        
        result.velocity_x = vel_x;
        result.velocity_y = vel_y;
        result.velocity_z = vel_z;
        result.position_x = pos_x;
        result.position_y = pos_y;
        result.position_z = pos_z;
        
        // Для сравнения
        result.mahony.pitch = result.pitch;
        result.mahony.roll = result.roll;
        result.mahony.yaw = result.yaw;
        result.mahony.vel_x = result.velocity_x;
        result.mahony.vel_y = result.velocity_y;
        result.mahony.vel_z = result.velocity_z;
        result.mahony.pos_x = result.position_x;
        result.mahony.pos_y = result.position_y;
        result.mahony.pos_z = result.position_z;
        
        return result;
    }
    
    void reset() override {
        q0 = 1.0; q1 = q2 = q3 = 0.0;
        pitch_rad = roll_rad = yaw_rad = 0;
        integralFBx = integralFBy = integralFBz = 0;
        gyro_bias_x = gyro_bias_y = gyro_bias_z = 0;
        acc_bias_x = acc_bias_y = acc_bias_z = 0;
        static_yaw_start = 0;
        static_counter = 0;
        is_in_static_mode = false;
        gravity_magnitude = 1.0;
        gravity_update_counter = 0;
        initialized = false;
        resetVelocityPosition();
    }
    
    std::string getName() const override {
        return "Improved Mahony Filter (kp=" + std::to_string(kp) + ", ki=" + std::to_string(ki) + ")";
    }
};

// =============== КАЛИБРАТОР ===============
class IMUCalibrator {
private:
    double accel_bias[3] = {0, 0, 0};
    double gyro_bias[3] = {0, 0, 0};
    bool calibrated = false;
    
public:
    void calibrateStatic(const std::vector<IMUData>& data, int samples = 1000) {
        if (data.empty() || data.size() < samples) {
            std::cerr << "ERROR: Not enough data for calibration!" << std::endl;
            return;
        }
        
        double sum_acc[3] = {0, 0, 0};
        double sum_gyro[3] = {0, 0, 0};
        
        // Используем первые samples записей
        for (int i = 0; i < samples; i++) {
            const auto& d = data[i];
            sum_acc[0] += d.acc_x;
            sum_acc[1] += d.acc_y;
            sum_acc[2] += d.acc_z;
            
            sum_gyro[0] += d.gyr_x;
            sum_gyro[1] += d.gyr_y;
            sum_gyro[2] += d.gyr_z;
        }
        
        // Средние значения
        for (int i = 0; i < 3; i++) {
            accel_bias[i] = sum_acc[i] / samples;
            gyro_bias[i] = sum_gyro[i] / samples;
        }
        
        // В статике акселерометр должен показывать (0, 0, -1)g
        // Поэтому для Z мы вычитаем 1g
        accel_bias[2] += 1.0;
        
        calibrated = true;
        
        ConsoleFormatter::printSection("CALIBRATION COMPLETE");
        ConsoleFormatter::printRow("Accelerometer bias X", accel_bias[0], "g", 8);
        ConsoleFormatter::printRow("Accelerometer bias Y", accel_bias[1], "g", 8);
        ConsoleFormatter::printRow("Accelerometer bias Z", accel_bias[2], "g", 8);
        ConsoleFormatter::printRow("Gyroscope bias X", gyro_bias[0], "deg/s", 6);
        ConsoleFormatter::printRow("Gyroscope bias Y", gyro_bias[1], "deg/s", 6);
        ConsoleFormatter::printRow("Gyroscope bias Z", gyro_bias[2], "deg/s", 6);
        ConsoleFormatter::endSection();
    }
    
    IMUData applyCalibration(const IMUData& raw) const {
        IMUData cal = raw;
        
        if (calibrated) {
            // Акселерометр
            cal.acc_x -= accel_bias[0];
            cal.acc_y -= accel_bias[1];
            cal.acc_z -= accel_bias[2];
            
            // Гироскоп
            cal.gyr_x -= gyro_bias[0];
            cal.gyr_y -= gyro_bias[1];
            cal.gyr_z -= gyro_bias[2];
        }
        
        return cal;
    }
    
    bool isCalibrated() const { return calibrated; }
    
    void reset() {
        for (int i = 0; i < 3; i++) {
            accel_bias[i] = 0;
            gyro_bias[i] = 0;
        }
        calibrated = false;
    }
};

// =============== ЧТЕНИЕ CSV ===============
class CSVReader {
public:
    static std::vector<IMUData> readIMUData(const std::string& filename) {
        std::vector<IMUData> data;
        std::ifstream file(filename);
        
        if (!file.is_open()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  Cannot open file: " << filename << "\n";
            ConsoleFormatter::endSection();
            return data;
        }
        
        std::string line;
        std::getline(file, line);
        
        int line_num = 1;
        while (std::getline(file, line)) {
            std::stringstream ss(line);
            std::string token;
            IMUData imu;
            
            try {
                // Парсинг CSV с разделителем ';'
                std::getline(ss, token, ';'); imu.cnt = std::stoi(token);
                std::getline(ss, token, ';'); imu.t = std::stod(token);
                std::getline(ss, token, ';'); imu.acc_x = std::stod(token);
                std::getline(ss, token, ';'); imu.acc_y = std::stod(token);
                std::getline(ss, token, ';'); imu.acc_z = std::stod(token);
                std::getline(ss, token, ';'); imu.gyr_x = std::stod(token);
                std::getline(ss, token, ';'); imu.gyr_y = std::stod(token);
                std::getline(ss, token, ';'); imu.gyr_z = std::stod(token);
                std::getline(ss, token, ';'); imu.roll = std::stod(token);
                std::getline(ss, token, ';'); imu.pitch = std::stod(token);
                std::getline(ss, token, ';'); imu.yaw = std::stod(token);
                std::getline(ss, token, ';'); imu.temp = std::stod(token);
                
                data.push_back(imu);
                
                // Прогресс каждые 100000 строк
                if (line_num % 100000 == 0) {
                    ConsoleFormatter::printProgressBar((line_num * 100) / 5500000);
                }
                line_num++;
                
            } catch (const std::exception& e) {
                // Пропускаем ошибки парсинга
            }
        }
        
        ConsoleFormatter::printProgressBar(100);
        std::cout << std::endl;
        
        ConsoleFormatter::printSection("DATA LOADED");
        ConsoleFormatter::printRow("Total records", data.size(), "records", 0);
        ConsoleFormatter::printRow("Start time", data.front().t, "s", 3);
        ConsoleFormatter::printRow("End time", data.back().t, "s", 3);
        ConsoleFormatter::printRow("Duration", data.back().t - data.front().t, "s", 1);
        ConsoleFormatter::endSection();
        
        return data;
    }
};

// =============== ГЛАВНОЕ ПРИЛОЖЕНИЕ ===============
class IMUFilterApp {
private:
    std::vector<IMUData> rawData;
    std::vector<IMUData> calibratedData;
    std::vector<FilteredData> filteredResults;
    std::vector<std::unique_ptr<IMUFilterBase>> filters;
    IMUCalibrator calibrator;
    std::string currentFile = "imu_data_basic.csv";
    
public:
    IMUFilterApp() {
        // Инициализация двух фильтров: Kalman и Mahony
        filters.push_back(std::make_unique<ImprovedKalmanFilter>());
        filters.push_back(std::make_unique<ImprovedMahonyFilter>(0.5, 0.001));
    }
    
    void run() {
        bool running = true;
        
        while (running) {
            displayMenu();
            
            int choice;
            std::cout << "\n  Choice: ";
            std::cin >> choice;
            
            switch (choice) {
                case 1: loadData(); break;
                case 2: calibrateData(); break;
                case 3: selectAndProcessFilter(); break;
                case 4: processAllFilters(); break;
                case 5: displayResults(); break;
                case 6: saveResults(); break;
                case 7: displayStatistics(); break;
                case 8: displayFilterComparison(); break;
                case 0: running = false; break;
                default: 
                    std::cout << "  ERROR: Invalid choice!\n";
            }
            
            if (running) {
                std::cout << "\n  Press Enter to continue...";
                std::cin.ignore();
                std::cin.get();
            }
        }
        
        ConsoleFormatter::printHeader("PROGRAM EXIT");
    }
    
private:
    void displayMenu() {
        system("cls || clear");
        
        ConsoleFormatter::printHeader("IMU FILTERING WITH DRIFT COMPENSATION");
        
        ConsoleFormatter::printSection("STATUS");
        ConsoleFormatter::printRowStr("Current file", currentFile, "");
        ConsoleFormatter::printRow("Loaded records", rawData.size(), "records", 0);
        ConsoleFormatter::printRowStr("Calibration", calibrator.isCalibrated() ? "Yes" : "No", "");
        ConsoleFormatter::printRow("Filtered results", filteredResults.size(), "points", 0);
        ConsoleFormatter::endSection();
        
        ConsoleFormatter::printSection("MENU");
        std::cout << "  1. Load data from CSV\n";
        std::cout << "  2. Calibrate IMU data\n";
        std::cout << "  3. Process with selected filter\n";
        std::cout << "  4. Process with ALL filters\n";
        std::cout << "  5. Show results\n";
        std::cout << "  6. Save results to file\n";
        std::cout << "  7. Show statistics\n";
        std::cout << "  8. Compare filters\n";
        std::cout << "  0. Exit\n";
        ConsoleFormatter::endSection();
    }
    
    void loadData() {
        ConsoleFormatter::printSection("LOADING DATA");
        rawData = CSVReader::readIMUData(currentFile);
        if (!rawData.empty()) {
            calibratedData.clear();
            filteredResults.clear();
        }
    }
    
    void calibrateData() {
        if (rawData.empty()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  No data for calibration!\n";
            ConsoleFormatter::endSection();
            return;
        }
        
        ConsoleFormatter::printSection("CALIBRATION");
        calibrator.calibrateStatic(rawData, 1000);
        
        calibratedData.clear();
        for (const auto& raw : rawData) {
            calibratedData.push_back(calibrator.applyCalibration(raw));
        }
    }
    
    void selectAndProcessFilter() {
        if (rawData.empty()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  No data to process!\n";
            ConsoleFormatter::endSection();
            return;
        }
        
        if (!calibrator.isCalibrated()) {
            ConsoleFormatter::printSection("WARNING");
            std::cout << "  Using UNCALIBRATED data!\n";
            ConsoleFormatter::endSection();
        }
        
        ConsoleFormatter::printSection("FILTER SELECTION");
        for (size_t i = 0; i < filters.size(); i++) {
            std::cout << "  " << (i + 1) << ". " << filters[i]->getName() << "\n";
        }
        ConsoleFormatter::endSection();
        
        int choice;
        std::cout << "  Select filter (1-" << filters.size() << "): ";
        std::cin >> choice;
        
        if (choice < 1 || choice > filters.size()) {
            std::cout << "  ERROR: Invalid choice!\n";
            return;
        }
        
        processWithFilter(choice - 1);
    }
    
    void processWithFilter(size_t filterIdx) {
        const std::vector<IMUData>& dataToProcess = 
            calibratedData.empty() ? rawData : calibratedData;
        
        if (dataToProcess.empty()) return;
        
        ConsoleFormatter::printSection("PROCESSING DATA");
        std::cout << "  Filter: " << filters[filterIdx]->getName() << "\n";
        std::cout << "  Records: " << dataToProcess.size() << "\n";
        ConsoleFormatter::endSection();
        
        filteredResults.clear();
        filters[filterIdx]->reset();
        filters[filterIdx]->initialize(dataToProcess[0]);
        
        auto start = std::chrono::high_resolution_clock::now();
        
        // Обработка с прогресс-баром
        size_t total = dataToProcess.size();
        size_t step = total / 100;
        
        for (size_t i = 0; i < total; i++) {
            double dt = (i == 0) ? 0.001 : (dataToProcess[i].t - dataToProcess[i-1].t);
            filters[filterIdx]->update(dataToProcess[i], dt);
            filteredResults.push_back(filters[filterIdx]->getFilteredData());
            
            if (step > 0 && i % step == 0) {
                ConsoleFormatter::printProgressBar((i * 100) / total);
            }
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        
        ConsoleFormatter::printProgressBar(100);
        std::cout << std::endl;
        
        ConsoleFormatter::printSection("PROCESSING COMPLETE");
        ConsoleFormatter::printRow("Processing time", duration.count(), "ms", 0);
        ConsoleFormatter::printRow("Results", filteredResults.size(), "points", 0);
        ConsoleFormatter::endSection();
    }
    
    void displayResults() {
        if (filteredResults.empty()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  No results to display!\n";
            ConsoleFormatter::endSection();
            return;
        }
        
        ConsoleFormatter::printSection("FILTERING RESULTS");
        
        // Первая точка
        ConsoleFormatter::printSubsection("FIRST POINT");
        const auto& first = filteredResults.front();
        ConsoleFormatter::printRow("Time", first.timestamp, "s", 3);
        ConsoleFormatter::printRow("Pitch angle", first.pitch, "deg", 3);
        ConsoleFormatter::printRow("Roll angle", first.roll, "deg", 3);
        ConsoleFormatter::printRow("Yaw angle", first.yaw, "deg", 3);
        ConsoleFormatter::printRow("Velocity X", first.velocity_x, "m/s", 4);
        ConsoleFormatter::printRow("Velocity Y", first.velocity_y, "m/s", 4);
        ConsoleFormatter::printRow("Velocity Z", first.velocity_z, "m/s", 4);
        ConsoleFormatter::printRow("Position X", first.position_x, "m", 4);
        ConsoleFormatter::printRow("Position Y", first.position_y, "m", 4);
        ConsoleFormatter::printRow("Position Z", first.position_z, "m", 4);
        ConsoleFormatter::endSection();
        
        // Последняя точка
        ConsoleFormatter::printSubsection("LAST POINT");
        const auto& last = filteredResults.back();
        ConsoleFormatter::printRow("Time", last.timestamp, "s", 3);
        ConsoleFormatter::printRow("Pitch angle", last.pitch, "deg", 3);
        ConsoleFormatter::printRow("Roll angle", last.roll, "deg", 3);
        ConsoleFormatter::printRow("Yaw angle", last.yaw, "deg", 3);
        ConsoleFormatter::printRow("Velocity X", last.velocity_x, "m/s", 4);
        ConsoleFormatter::printRow("Velocity Y", last.velocity_y, "m/s", 4);
        ConsoleFormatter::printRow("Velocity Z", last.velocity_z, "m/s", 4);
        ConsoleFormatter::printRow("Position X", last.position_x, "m", 4);
        ConsoleFormatter::printRow("Position Y", last.position_y, "m", 4);
        ConsoleFormatter::printRow("Position Z", last.position_z, "m", 4);
        
        // Анализ дрейфа
        ConsoleFormatter::printSubsection("DRIFT ANALYSIS");
        double drift_x = last.position_x - first.position_x;
        double drift_y = last.position_y - first.position_y;
        double drift_z = last.position_z - first.position_z;
        double total_drift = sqrt(drift_x*drift_x + drift_y*drift_y + drift_z*drift_z);
        double duration_hr = (last.timestamp - first.timestamp) / 3600.0;
        
        ConsoleFormatter::printRow("Position drift X", drift_x, "m", 2);
        ConsoleFormatter::printRow("Position drift Y", drift_y, "m", 2);
        ConsoleFormatter::printRow("Position drift Z", drift_z, "m", 2);
        ConsoleFormatter::printRow("Total drift", total_drift, "m", 2);
        ConsoleFormatter::printRow("Drift per hour", total_drift / duration_hr, "m/h", 2);
        ConsoleFormatter::endSection();
    }
    
    void saveResults() {
        if (filteredResults.empty()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  No results to save!\n";
            ConsoleFormatter::endSection();
            return;
        }
        
        std::string filename = "filtered_results.csv";
        std::ofstream file(filename);
        
        if (!file.is_open()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  Cannot create file!\n";
            ConsoleFormatter::endSection();
            return;
        }
        
        // Заголовок
        file << "Time(s);Pitch(deg);Roll(deg);Yaw(deg);";
        file << "Vx(m/s);Vy(m/s);Vz(m/s);X(m);Y(m);Z(m);";
        file << "Pitch_KF;Roll_KF;Yaw_KF;Vx_KF;Vy_KF;Vz_KF;X_KF;Y_KF;Z_KF;";
        file << "Pitch_MH;Roll_MH;Yaw_MH;Vx_MH;Vy_MH;Vz_MH;X_MH;Y_MH;Z_MH\n";
        
        // Данные
        for (const auto& result : filteredResults) {
            file << std::fixed << std::setprecision(10);
            file << result.timestamp << ";"
                 << result.pitch << ";" << result.roll << ";" << result.yaw << ";"
                 << result.velocity_x << ";" << result.velocity_y << ";" << result.velocity_z << ";"
                 << result.position_x << ";" << result.position_y << ";" << result.position_z << ";"
                 << result.kalman.pitch << ";" << result.kalman.roll << ";" << result.kalman.yaw << ";"
                 << result.kalman.vel_x << ";" << result.kalman.vel_y << ";" << result.kalman.vel_z << ";"
                 << result.kalman.pos_x << ";" << result.kalman.pos_y << ";" << result.kalman.pos_z << ";"
                 << result.mahony.pitch << ";" << result.mahony.roll << ";" << result.mahony.yaw << ";"
                 << result.mahony.vel_x << ";" << result.mahony.vel_y << ";" << result.mahony.vel_z << ";"
                 << result.mahony.pos_x << ";" << result.mahony.pos_y << ";" << result.mahony.pos_z << "\n";
        }
        
        file.close();
        
        ConsoleFormatter::printSection("SAVED");
        std::cout << "  File saved: " << filename << "\n";
        ConsoleFormatter::printRow("Records saved", filteredResults.size(), "records", 0);
        ConsoleFormatter::endSection();
    }
    
    void displayStatistics() {
        if (filteredResults.empty()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  No data for statistics!\n";
            ConsoleFormatter::endSection();
            return;
        }
        
        ConsoleFormatter::printSection("STATISTICS");
        
        // Вычисляем статистику
        double max_vel = 0, max_pos = 0;
        double sum_vel[3] = {0, 0, 0};
        double sum_pos[3] = {0, 0, 0};
        double min_vel = std::numeric_limits<double>::max();
        double min_pos = std::numeric_limits<double>::max();
        
        for (const auto& result : filteredResults) {
            double vel = sqrt(result.velocity_x*result.velocity_x + 
                             result.velocity_y*result.velocity_y + 
                             result.velocity_z*result.velocity_z);
            double pos = sqrt(result.position_x*result.position_x + 
                             result.position_y*result.position_y + 
                             result.position_z*result.position_z);
            
            max_vel = std::max(max_vel, vel);
            max_pos = std::max(max_pos, pos);
            min_vel = std::min(min_vel, vel);
            min_pos = std::min(min_pos, pos);
            
            sum_vel[0] += result.velocity_x;
            sum_vel[1] += result.velocity_y;
            sum_vel[2] += result.velocity_z;
            
            sum_pos[0] += result.position_x;
            sum_pos[1] += result.position_y;
            sum_pos[2] += result.position_z;
        }
        
        size_t n = filteredResults.size();
        
        ConsoleFormatter::printSubsection("VELOCITY");
        ConsoleFormatter::printRow("Maximum", max_vel, "m/s", 4);
        ConsoleFormatter::printRow("Minimum", min_vel, "m/s", 4);
        ConsoleFormatter::printRow("Average X", sum_vel[0]/n, "m/s", 6);
        ConsoleFormatter::printRow("Average Y", sum_vel[1]/n, "m/s", 6);
        ConsoleFormatter::printRow("Average Z", sum_vel[2]/n, "m/s", 6);
        ConsoleFormatter::endSection();
        
        ConsoleFormatter::printSubsection("POSITION");
        ConsoleFormatter::printRow("Maximum displacement", max_pos, "m", 3);
        ConsoleFormatter::printRow("Minimum displacement", min_pos, "m", 3);
        ConsoleFormatter::printRow("Average X", sum_pos[0]/n, "m", 3);
        ConsoleFormatter::printRow("Average Y", sum_pos[1]/n, "m", 3);
        ConsoleFormatter::printRow("Average Z", sum_pos[2]/n, "m", 3);
        
        const auto& last = filteredResults.back();
        double total_disp = sqrt(last.position_x*last.position_x + 
                                last.position_y*last.position_y + 
                                last.position_z*last.position_z);
        ConsoleFormatter::printRow("Total displacement", total_disp, "m", 3);
        ConsoleFormatter::endSection();
    }
    
    void displayFilterComparison() {
        if (filteredResults.empty()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  No data for comparison!\n";
            ConsoleFormatter::endSection();
            return;
        }
        
        ConsoleFormatter::printSection("FILTER COMPARISON");
        
        // Сравниваем последние значения
        const auto& last = filteredResults.back();
        
        ConsoleFormatter::printSubsection("IMPROVED KALMAN FILTER");
        ConsoleFormatter::printRow("Pitch", last.kalman.pitch, "deg", 3);
        ConsoleFormatter::printRow("Roll", last.kalman.roll, "deg", 3);
        ConsoleFormatter::printRow("Yaw", last.kalman.yaw, "deg", 3);
        ConsoleFormatter::printRow("Velocity X", last.kalman.vel_x, "m/s", 4);
        ConsoleFormatter::printRow("Velocity Y", last.kalman.vel_y, "m/s", 4);
        ConsoleFormatter::printRow("Velocity Z", last.kalman.vel_z, "m/s", 4);
        ConsoleFormatter::printRow("Position X", last.kalman.pos_x, "m", 2);
        ConsoleFormatter::printRow("Position Y", last.kalman.pos_y, "m", 2);
        ConsoleFormatter::printRow("Position Z", last.kalman.pos_z, "m", 2);
        ConsoleFormatter::endSection();
        
        ConsoleFormatter::printSubsection("MAHONY FILTER");
        ConsoleFormatter::printRow("Pitch", last.mahony.pitch, "deg", 3);
        ConsoleFormatter::printRow("Roll", last.mahony.roll, "deg", 3);
        ConsoleFormatter::printRow("Yaw", last.mahony.yaw, "deg", 3);
        ConsoleFormatter::printRow("Velocity X", last.mahony.vel_x, "m/s", 4);
        ConsoleFormatter::printRow("Velocity Y", last.mahony.vel_y, "m/s", 4);
        ConsoleFormatter::printRow("Velocity Z", last.mahony.vel_z, "m/s", 4);
        ConsoleFormatter::printRow("Position X", last.mahony.pos_x, "m", 2);
        ConsoleFormatter::printRow("Position Y", last.mahony.pos_y, "m", 2);
        ConsoleFormatter::printRow("Position Z", last.mahony.pos_z, "m", 2);
        ConsoleFormatter::endSection();
        
        ConsoleFormatter::printSubsection("RECOMMENDATIONS");
        std::cout << "  * Kalman: Лучше для точных измерений, требует настройки параметров\n";
        std::cout << "  * Mahony: Более устойчив к дрейфу, лучше работает со статичными данными\n";
        std::cout << "  * Оба фильтра используют компенсацию дрейфа и ZUPT\n";
        ConsoleFormatter::endSection();
    }
    
    void processAllFilters() {
        if (rawData.empty()) {
            ConsoleFormatter::printSection("ERROR");
            std::cout << "  No data to process!\n";
            ConsoleFormatter::endSection();
            return;
        }
        
        const std::vector<IMUData>& dataToProcess = 
            calibratedData.empty() ? rawData : calibratedData;
        
        ConsoleFormatter::printSection("PROCESSING WITH ALL FILTERS");
        
        // Векторы для результатов каждого фильтра
        std::vector<std::vector<FilteredData>> allResults(filters.size());
        
        auto start = std::chrono::high_resolution_clock::now();
        
        // Запускаем каждый фильтр
        for (size_t f = 0; f < filters.size(); f++) {
            ConsoleFormatter::printSubsection(filters[f]->getName());
            
            filters[f]->reset();
            filters[f]->initialize(dataToProcess[0]);
            
            std::vector<FilteredData> filterResults;
            
            size_t total = dataToProcess.size();
            size_t step = total / 20;
            
            for (size_t i = 0; i < total; i++) {
                double dt = (i == 0) ? 0.001 : (dataToProcess[i].t - dataToProcess[i-1].t);
                filters[f]->update(dataToProcess[i], dt);
                filterResults.push_back(filters[f]->getFilteredData());
                
                // Прогресс
                if (step > 0 && i % step == 0) {
                    ConsoleFormatter::printProgressBar((i * 100) / total);
                }
            }
            
            ConsoleFormatter::printProgressBar(100);
            std::cout << "\n  Completed: " << filterResults.size() << " points\n";
            
            allResults[f] = filterResults;
        }
        
        // Комбинируем результаты (берем первый фильтр как основной)
        filteredResults.clear();
        if (!allResults.empty()) {
            filteredResults = allResults[0];
            
            // Копируем результаты каждого фильтра
            for (size_t i = 0; i < filteredResults.size(); i++) {
                if (allResults.size() > 0 && i < allResults[0].size()) {
                    filteredResults[i].kalman = allResults[0][i].kalman;
                }
                if (allResults.size() > 1 && i < allResults[1].size()) {
                    filteredResults[i].mahony = allResults[1][i].mahony;
                }
            }
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        
        ConsoleFormatter::printSection("ALL FILTERS PROCESSING COMPLETE");
        ConsoleFormatter::printRow("Total time", duration.count(), "ms", 0);
        ConsoleFormatter::printRow("Results", filteredResults.size(), "points", 0);
        ConsoleFormatter::endSection();
    }
};

// =============== ТОЧКА ВХОДА ===============
int main() {
    try {
        IMUFilterApp app;
        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}