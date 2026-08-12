import time
from collections import deque

import numpy as np
from redis_client import redis_client

class GlobalIdProcess:

    def __init__(
        self,
        camera_ids,
        similarity_threshold=0.75,
        max_embeddings=20,
        max_person_age=30.0
    ):

        self.camera_ids = camera_ids


        self.similarity_threshold = (
            similarity_threshold
        )

        self.max_embeddings = max_embeddings

        self.max_person_age = max_person_age


        self.next_global_id = 1

        # ==========================================
        # OSOBY
        #
        # global_id -> {
        #     embeddings: [...],
        #     last_seen: ...,
        #     tracks: {
        #         camera_id: local_id
        #     }
        # }
        # ==========================================

        self.persons = {}

        # ==========================================
        # LOCAL ID -> GLOBAL ID
        #
        # (camera_id, local_id) -> global_id
        # ==========================================

        self.local_to_global = {}

        # ==========================================
        # REDIS STREAMY
        # ==========================================

        self.streams = {
            camera_id:
                f"reid:camera:{camera_id}"
            for camera_id in camera_ids
        }

        # ==========================================
        # OSTATNI ODCZYTANY ID STREAMA
        #
        # "$" = tylko nowe wiadomości
        # ==========================================

        self.last_ids = {
            camera_id: "$"
            for camera_id in camera_ids
        }

    # ==================================================
    # COSINE SIMILARITY
    # ==================================================

    @staticmethod
    def cosine_similarity(
        embedding_a,
        embedding_b
    ):

        embedding_a = np.asarray(
            embedding_a,
            dtype=np.float32
        )

        embedding_b = np.asarray(
            embedding_b,
            dtype=np.float32
        )

        norm_a = np.linalg.norm(
            embedding_a
        )

        norm_b = np.linalg.norm(
            embedding_b
        )

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = np.dot(
            embedding_a,
            embedding_b
        ) / (
            norm_a * norm_b
        )

        return float(similarity)

    # ==================================================
    # STREAMY + OSTATNIE ID
    # ==================================================

    def get_streams(self):

        result = {}

        for camera_id in self.camera_ids:

            stream_name = self.streams[
                camera_id
            ]

            last_id = self.last_ids[
                camera_id
            ]

            result[stream_name] = last_id

        return result

    # ==================================================
    # SZUKANIE NAJLEPSZEGO MATCHA
    # ==================================================

    def find_best_match(
        self,
        embedding
    ):

        best_global_id = None
        best_similarity = -1.0

        # ==========================================
        # Przechodzimy po wszystkich osobach
        # ==========================================

        for global_id, person in self.persons.items():

            # ======================================
            # Przechodzimy po historii embeddingów
            # ======================================

            for old_embedding in person["embeddings"]:

                similarity = self.cosine_similarity(
                    embedding,
                    old_embedding
                )

                if similarity > best_similarity:

                    best_similarity = similarity

                    best_global_id = global_id

        return (
            best_global_id,
            best_similarity
        )

    # ==================================================
    # TWORZENIE NOWEJ OSOBY
    # ==================================================

    def create_person(
        self,
        camera_id,
        local_id,
        embedding
    ):

        global_id = self.next_global_id

        self.next_global_id += 1

        now = time.time()

        # ==========================================
        # Tworzymy osobę
        # ==========================================

        self.persons[global_id] = {

            "embeddings": deque(
                [embedding],
                maxlen=self.max_embeddings
            ),

            "last_seen": now,

            "tracks": {
                camera_id: local_id
            }
        }

        # ==========================================
        # Zapamiętujemy lokalny track
        # ==========================================

        self.local_to_global[
            (
                camera_id,
                local_id
            )
        ] = global_id

        print(
            f"[GLOBAL] "
            f"camera={camera_id} "
            f"local={local_id} "
            f"best_global={best_global_id} "
            f"similarity={similarity:.4f}"
        )

        return global_id

    # ==================================================
    # AKTUALIZACJA ISTNIEJĄCEJ OSOBY
    # ==================================================

    def update_person(
        self,
        global_id,
        camera_id,
        local_id,
        embedding
    ):

        person = self.persons[
            global_id
        ]

        # ==========================================
        # Dodaj embedding do historii
        # ==========================================

        person["embeddings"].append(
            embedding
        )

        # ==========================================
        # Aktualizujemy czas
        # ==========================================

        person["last_seen"] = time.time()

        # ==========================================
        # Zapamiętujemy track kamery
        # ==========================================

        person["tracks"][
            camera_id
        ] = local_id

        # ==========================================
        # Mapowanie local -> global
        # ==========================================

        self.local_to_global[
            (
                camera_id,
                local_id
            )
        ] = global_id

    # ==================================================
    # PRZETWARZANIE EMBEDDINGU
    # ==================================================

    def process_embedding(
        self,
        camera_id,
        local_id,
        embedding
    ):

        local_key = (
            camera_id,
            local_id
        )

        # ==========================================
        # 1. ZNAMY JUŻ TEN TRACK
        # ==========================================

        if local_key in self.local_to_global:

            global_id = self.local_to_global[
                local_key
            ]

            self.update_person(
                global_id=global_id,
                camera_id=camera_id,
                local_id=local_id,
                embedding=embedding
            )

            print(
                f"[GLOBAL] KNOWN TRACK | "
                f"camera={camera_id} | "
                f"local={local_id} | "
                f"GLOBAL={global_id}"
            )

            return global_id

        # ==========================================
        # 2. NOWY TRACK
        #
        # Szukamy osoby po embeddingu
        # ==========================================

        (
            best_global_id,
            similarity
        ) = self.find_best_match(
            embedding
        )

        # ==========================================
        # 3. ZNALEZIONO OSOBĘ
        # ==========================================

        if (
            best_global_id is not None
            and similarity >= self.similarity_threshold
        ):

            self.update_person(
                global_id=best_global_id,
                camera_id=camera_id,
                local_id=local_id,
                embedding=embedding
            )

            print(
                f"[GLOBAL] MATCH | "
                f"camera={camera_id} | "
                f"local={local_id} | "
                f"GLOBAL={best_global_id} | "
                f"similarity={similarity:.4f}"
            )

            return best_global_id

        # ==========================================
        # 4. BRAK MATCHA
        #
        # Tworzymy nową osobę
        # ==========================================

        return self.create_person(
            camera_id=camera_id,
            local_id=local_id,
            embedding=embedding
        )

    # ==================================================
    # PUBLIKOWANIE GLOBAL ID
    # ==================================================

    def publish_global_id(
        self,
        camera_id,
        local_id,
        global_id
    ):

        stream_name = (
            f"global:camera:{camera_id}"
        )

        redis_client.xadd(
            stream_name,
            {
                "camera_id": str(
                    camera_id
                ),

                "local_id": str(
                    local_id
                ),

                "global_id": str(
                    global_id
                ),

                "timestamp": str(
                    time.time()
                )
            }
        )

    # ==================================================
    # USUWANIE STARYCH OSÓB
    # ==================================================

    def cleanup(self):

        now = time.time()

        to_remove = []

        # ==========================================
        # Szukamy starych osób
        # ==========================================

        for global_id, person in self.persons.items():

            age = (
                now
                - person["last_seen"]
            )

            if age > self.max_person_age:

                to_remove.append(
                    global_id
                )

        # ==========================================
        # Usuwamy
        # ==========================================

        for global_id in to_remove:

            person = self.persons[
                global_id
            ]

            # --------------------------------------
            # Usuwamy mapowania local -> global
            # --------------------------------------

            for camera_id, local_id in (
                person["tracks"].items()
            ):

                self.local_to_global.pop(
                    (
                        camera_id,
                        local_id
                    ),
                    None
                )

            # --------------------------------------
            # Usuwamy osobę
            # --------------------------------------

            del self.persons[
                global_id
            ]

            print(
                f"[GLOBAL] USUNIĘTO | "
                f"GLOBAL={global_id}"
            )

    # ==================================================
    # STATUS
    # ==================================================

    def print_status(self):

        print(
            "\n========== GLOBAL IDS =========="
        )

        for global_id, person in (
            self.persons.items()
        ):

            age = (
                time.time()
                - person["last_seen"]
            )

            print(
                f"GLOBAL={global_id} | "
                f"embeddings="
                f"{len(person['embeddings'])} | "
                f"tracks="
                f"{person['tracks']} | "
                f"age={age:.1f}s"
            )

        print(
            "================================\n"
        )

    # ==================================================
    # GŁÓWNA PĘTLA
    # ==================================================

    def run(self):

        print(
            "[GLOBAL] GlobalIdProcess uruchomiony"
        )

        print(
            f"[GLOBAL] Kamery: "
            f"{self.camera_ids}"
        )

        print(
            f"[GLOBAL] Threshold: "
            f"{self.similarity_threshold}"
        )

        print(
            "[GLOBAL] Nasłuchuję:"
        )

        for camera_id in self.camera_ids:

            print(
                f"    reid:camera:{camera_id}"
            )

        while True:

            try:

                # ==================================
                # Odczyt wszystkich kamer
                # ==================================

                messages = redis_client.xread(
                    self.get_streams(),
                    count=20,
                    block=1000
                )

                # ==================================
                # Brak nowych wiadomości
                # ==================================

                if not messages:

                    self.cleanup()

                    continue

                # ==================================
                # Przetwarzanie streamów
                # ==================================

                for stream_name, entries in messages:

                    # --------------------------------
                    # stream_name może być bytes
                    # --------------------------------

                    if isinstance(
                        stream_name,
                        bytes
                    ):

                        stream_name = (
                            stream_name.decode()
                        )

                    # --------------------------------
                    # Ustalamy kamerę
                    # --------------------------------

                    camera_id = None

                    for cid, stream in (
                        self.streams.items()
                    ):

                        if stream == stream_name:

                            camera_id = cid

                            break

                    if camera_id is None:

                        print(
                            f"[GLOBAL] "
                            f"Nieznany stream: "
                            f"{stream_name}"
                        )

                        continue

                    # ==================================
                    # Wiadomości
                    # ==================================

                    for message_id, data in entries:

                        # ------------------------------
                        # Zapamiętujemy ostatni ID
                        # ------------------------------

                        self.last_ids[
                            camera_id
                        ] = message_id

                        # ------------------------------
                        # Odczyt local ID
                        # ------------------------------

                        local_id = int(
                            data[b"local_id"]
                        )

                        # ------------------------------
                        # Odczyt embeddingu
                        # ------------------------------

                        embedding = np.frombuffer(
                            data[b"embedding"],
                            dtype=np.float32
                        ).copy()

                        # ------------------------------
                        # Sprawdzenie embeddingu
                        # ------------------------------

                        if embedding.size == 0:

                            print(
                                "[GLOBAL] "
                                "Pusty embedding"
                            )

                            continue

                        print(
                            f"[GLOBAL] EMBEDDING | "
                            f"camera={camera_id} | "
                            f"local={local_id} | "
                            f"shape={embedding.shape}"
                        )

                        # ==================================
                        # GLOBAL ID
                        # ==================================

                        global_id = (
                            self.process_embedding(
                                camera_id=camera_id,
                                local_id=local_id,
                                embedding=embedding
                            )
                        )

                        # ==================================
                        # WYNIK
                        # ==================================

                        print(
                            f"[GLOBAL] RESULT | "
                            f"camera={camera_id} | "
                            f"local={local_id} | "
                            f"GLOBAL={global_id}"
                        )

                        # ==================================
                        # Zapis do Redis
                        # ==================================

                        self.publish_global_id(
                            camera_id=camera_id,
                            local_id=local_id,
                            global_id=global_id
                        )

                # ==================================
                # Cleanup
                # ==================================

                self.cleanup()

            except Exception as e:

                print(
                    f"[GLOBAL] ERROR: {e}"
                )

                time.sleep(1)


# ======================================================
# URUCHOMIENIE BEZPOŚREDNIE
# ======================================================

if __name__ == "__main__":

    cameras = [
        0
    ]

    process = GlobalIdProcess(
        camera_ids=cameras,

        similarity_threshold=0.75,

        max_embeddings=20,

        max_person_age=30
    )

    process.run()