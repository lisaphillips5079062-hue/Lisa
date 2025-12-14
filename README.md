import numpy as np
import matplotlib.pyplot as plt

# --- 1. ИМИТАЦИЯ ГЕНЕРАЦИИ СИГНАЛА С ШУМОМ ---

def generate_k_space_with_noise(image_size=256, noise_level=0.05, undersampling_factor=1.0):
    """
    Имитирует заполнение K-пространства, добавляя шум и опционально
    моделируя усечение (быстрый сбор данных).
    """
    
    # 1. Создание Фантома (Идеальное изображение)
    phantom = np.zeros((image_size, image_size))
    r, c = np.ogrid[:image_size, :image_size]
    center_r, center_c = image_size // 2, image_size // 2
    
    # "Мозг" и "Опухоль"
    phantom_mask = (r - center_r)**2 + (c - center_c)**2 <= (image_size * 0.3)**2
    phantom[phantom_mask] = 1.0
    small_mask = (r - center_r + 30)**2 + (c - center_c - 30)**2 <= (image_size * 0.08)**2
    phantom[small_mask] = 0.5 
    
    # K-пространство идеального сигнала
    k_space_data = np.fft.fftshift(np.fft.fft2(phantom))
    
    # 2. Добавление Гауссовского шума (имитация шума приемника)
    # Шум добавляется в комплексные K-space данные
    noise = np.random.normal(0, noise_level, k_space_data.shape) + \
            1j * np.random.normal(0, noise_level, k_space_data.shape)
    
    noisy_k_space = k_space_data + noise
    
    # 3. Моделирование Усечения K-пространства (Undersampling)
    if undersampling_factor < 1.0:
        # Усечение по фазовому направлению (например, ускорение)
        lines_to_keep = int(image_size * undersampling_factor)
        start_line = (image_size - lines_to_keep) // 2
        end_line = start_line + lines_to_keep
        
        # Создаем маску: оставляем только центральные линии (более важные)
        sampling_mask = np.zeros(k_space_data.shape, dtype=bool)
        sampling_mask[:, start_line:end_line] = True
        
        # Обнуляем данные в несобранных областях
        noisy_k_space_sampled = noisy_k_space * sampling_mask
        print(f"   Усечение: собрано {lines_to_keep} из {image_size} линий K-пространства.")
    else:
        noisy_k_space_sampled = noisy_k_space
        
    print(f"   Шум добавлен (уровень: {noise_level}).")
    return noisy_k_space_sampled, phantom


# --- 2. ОБРАБОТКА ДАННЫХ И РЕКОНСТРУКЦИЯ ---

def reconstruct_image(k_space_data):
    """
    Выполняет обратное преобразование Фурье для реконструкции изображения.
    """
    
    shifted_k_space = np.fft.ifftshift(k_space_data)
    reconstructed_image = np.fft.ifft2(shifted_k_space)
    
    magnitude_image = np.abs(reconstructed_image)
    magnitude_image = magnitude_image / magnitude_image.max()
    
    return magnitude_image


# --- 3. ФУНКЦИЯ ЗАПУСКА И ВИЗУАЛИЗАЦИЯ ---

def run_mri_simulation(size=256, noise=0.05, undersampling=0.5):
    """Выполняет симуляцию с заданными параметрами шума и усечения."""
    
    print(f"\n--- Запуск симуляции МРТ (Размер: {size}x{size}) ---")
    
    # 1. Генерация и сбор данных
    k_space_noisy, ideal_image = generate_k_space_with_noise(
        image_size=size, 
        noise_level=noise, 
        undersampling_factor=undersampling
    )
    
    # 2. Реконструкция
    reconstructed_image = reconstruct_image(k_space_noisy)
    
    # 3. Визуализация
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Идеальное (фантомное) изображение
    axes[0].imshow(ideal_image, cmap='gray')
    axes[0].set_title('A) Идеальный Фантом (Цель)')
    axes[0].axis('off')

    # K-пространство (после сбора/усечения)
    axes[1].imshow(np.log(np.abs(k_space_noisy) + 1), cmap='gray')
    axes[1].set_title(f'B) K-пространство (Шум + Усечение {undersampling*100:.0f}%)')
    axes[1].axis('off')
    
    # Реконструированное изображение
    axes[2].imshow(reconstructed_image, cmap='gray')
    axes[2].set_title('C) Реконструированное изображение (Результат)')
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    
    # Сценарий 1: Высокий шум, небольшое усечение
    run_mri_simulation(size=256, noise=0.1, undersampling=0.8) 
    
    # Сценарий 2: Низкий шум, сильное усечение (должны появиться артефакты!)
    # Обратите внимание на артефакты "Ghosting" (размытие) и "Aliasing" (наложение)
    # 
    run_mri_simulation(size=256, noise=0.01, undersampling=0.3)
