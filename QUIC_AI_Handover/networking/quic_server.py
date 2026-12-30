
import asyncio
import datetime

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from aioquic.asyncio import serve
from aioquic.asyncio.protocol import QuicConnectionProtocol
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import StreamDataReceived


def load_test_certificate(configuration):
    """Self-signed certificate made in memory, so no private key is stored."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    configuration.certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    configuration.private_key = key


class EchoProtocol(QuicConnectionProtocol):

    def quic_event_received(self, event):

        if isinstance(event, StreamDataReceived):

            self._quic.send_stream_data(
                event.stream_id,
                event.data,
                end_stream=event.end_stream
            )

            self.transmit()


async def main():

    configuration = QuicConfiguration(
        is_client=False,
        alpn_protocols=["echo"]
    )

    load_test_certificate(configuration)

    await serve(
        "127.0.0.1",
        4433,
        configuration=configuration,
        create_protocol=EchoProtocol
    )

    print("QUIC server running on 127.0.0.1:4433")

    await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
