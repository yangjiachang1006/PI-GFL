from pathlib import Path
import numpy as np


def read_and_print_npy(file_path):
    """
    璇诲彇.npy鏂囦欢骞惰緭鍑哄叾涓殑鏁版嵁

    鍙傛暟:
        file_path (str): .npy鏂囦欢鐨勮矾寰勶紙缁濆璺緞鎴栫浉瀵硅矾寰勶級
    """
    try:
        # 璇诲彇.npy鏂囦欢锛屽姞杞芥暟鎹埌NumPy鏁扮粍
        data = np.load(file_path, allow_pickle=True)

        # 杈撳嚭鏁版嵁鐨勫熀鏈俊鎭?
        print("=" * 50)
        print(f"鏂囦欢 {file_path} 鐨勬暟鎹俊鎭細")
        print("=" * 50)
        print(f"鏁版嵁绫诲瀷: {data.dtype}")
        print(f"鏁版嵁褰㈢姸(缁村害): {data.shape}")
        print(f"鏁版嵁鎬诲厓绱犱釜鏁? {data.size}")
        print("\n鏁版嵁鍐呭锛?)
        print("-" * 30)

        # 杈撳嚭鏁版嵁鏈韩
        print(data)

        # 濡傛灉鏁版嵁鏄珮缁存暟缁勶紝鍙€夋嫨鎬ц緭鍑哄墠N琛?鍏冪礌锛堥伩鍏嶆暟鎹繃澶氬埛灞忥級
        if data.size > 100:
            print("\n鎻愮ず锛氭暟鎹噺杈冨ぇ锛屼粎灞曠ず鍓?00涓厓绱狅細")
            print(data.flatten()[:300])  # 灞曞钩鏁扮粍鍚庡彇鍓?0涓厓绱?

    except FileNotFoundError:
        print(f"閿欒锛氭湭鎵惧埌鏂囦欢 {file_path}锛岃妫€鏌ユ枃浠惰矾寰勬槸鍚︽纭紒")
    except Exception as e:
        print(f"璇诲彇鏂囦欢鏃跺彂鐢熼敊璇細{str(e)}")


# 涓荤▼搴忓叆鍙?
if __name__ == "__main__":
    # 鏇挎崲涓轰綘鐨?npy鏂囦欢璺緞锛堢ず渚嬶細"./data.npy" 鎴?"C:/test/array.npy"锛?
    npy_file_path = str(Path(__file__).resolve().parent / "gt.npy")

    # 璋冪敤鍑芥暟璇诲彇骞惰緭鍑烘暟鎹?
    read_and_print_npy(npy_file_path)
