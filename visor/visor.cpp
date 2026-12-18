// visor.cpp
// Visor OpenGL (GLUT) para los resultados del escáner: mallas y nubes de puntos
// con color en formato PLY (binario o ASCII), OBJ (con color por vértice
// opcional: "v x y z r g b") y XYZ (solo puntos, una línea "x y z" por punto).
//
// Uso:
//   ./visor ../resultados/torito/malla.obj
//   ./visor ../resultados/torito/nube.xyz
//   ./visor ../ejemplo/torito/intentos/1/malla.ply
//   ./visor ../ejemplo/torito/intentos/1/nube.ply
//   ./visor modelo.ply --captura foto.ppm     (dibuja una vez, guarda la imagen y sale)
//   ./visor modelo.ply --modo w --zoom 2      (modo inicial p/w/f y acercamiento)
//
// Controles:
//   Ratón (arrastrar) / flechas   rotar
//   Rueda o + / -                 acercar / alejar
//   P  puntos     W  alambre     F  sólido
//   C  color del modelo / gris    [ ]  tamaño de punto
//   R  reiniciar vista            Esc  salir
//
// Si el PLY trae el comentario "nube_orientacion" (lo escribe el pipeline), se
// aplica esa matriz para ver el objeto con la vertical hacia arriba.
#include <GL/glut.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

// ============================================================
// Modelo
// ============================================================

struct Modelo {
    vector<float> vertices;        // x, y, z por vértice
    vector<unsigned char> colores; // r, g, b por vértice (vacío si no hay color)
    vector<unsigned> indices;      // 3 índices por triángulo
    vector<float> normales;        // normal por vértice (solo mallas)
    array<double, 16> orientacion{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    bool orientado = false;  // true si el PLY trae el comentario nube_orientacion

    size_t numVertices() const { return vertices.size() / 3; }
    size_t numTriangulos() const { return indices.size() / 3; }
};

// ============================================================
// Lectura de PLY (binary_little_endian o ascii)
// ============================================================

// Tamaño en bytes de un tipo escalar de PLY.
int tamanoTipo(const string& t) {
    if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
    if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
    if (t == "int" || t == "uint" || t == "float" || t == "int32" || t == "uint32" || t == "float32") return 4;
    if (t == "double" || t == "float64") return 8;
    throw runtime_error("Tipo PLY desconocido: " + t);
}

// Convierte el valor binario de un tipo PLY a double.
double leerValor(const unsigned char* p, const string& t) {
    if (t == "char" || t == "int8") return *reinterpret_cast<const int8_t*>(p);
    if (t == "uchar" || t == "uint8") return *p;
    int16_t s; uint16_t us; int32_t i; uint32_t ui; float f; double d;
    if (t == "short" || t == "int16") { memcpy(&s, p, 2); return s; }
    if (t == "ushort" || t == "uint16") { memcpy(&us, p, 2); return us; }
    if (t == "int" || t == "int32") { memcpy(&i, p, 4); return i; }
    if (t == "uint" || t == "uint32") { memcpy(&ui, p, 4); return ui; }
    if (t == "float" || t == "float32") { memcpy(&f, p, 4); return f; }
    memcpy(&d, p, 8);
    return d;
}

struct Propiedad {
    string nombre, tipo;
    bool esLista = false;
    string tipoCantidad;  // solo listas
};

struct Elemento {
    string nombre;
    size_t cantidad = 0;
    vector<Propiedad> propiedades;
};

void cargarPLY(const string& ruta, Modelo& m) {
    ifstream archivo(ruta, ios::binary);
    if (!archivo) throw runtime_error("No se pudo abrir " + ruta);

    // --- Cabecera ---
    string linea, formato;
    vector<Elemento> elementos;
    getline(archivo, linea);
    if (linea.rfind("ply", 0) != 0) throw runtime_error("No es un archivo PLY: " + ruta);
    while (getline(archivo, linea)) {
        if (!linea.empty() && linea.back() == '\r') linea.pop_back();
        istringstream ss(linea);
        string clave;
        ss >> clave;
        if (clave == "format") {
            ss >> formato;
        } else if (clave == "comment") {
            string etiqueta;
            ss >> etiqueta;
            if (etiqueta == "nube_orientacion") {
                for (double& v : m.orientacion) ss >> v;
                m.orientado = bool(ss);
            }
        } else if (clave == "element") {
            Elemento e;
            ss >> e.nombre >> e.cantidad;
            elementos.push_back(e);
        } else if (clave == "property" && !elementos.empty()) {
            Propiedad p;
            string tipo;
            ss >> tipo;
            if (tipo == "list") {
                p.esLista = true;
                ss >> p.tipoCantidad >> p.tipo >> p.nombre;
            } else {
                p.tipo = tipo;
                ss >> p.nombre;
            }
            elementos.back().propiedades.push_back(p);
        } else if (clave == "end_header") {
            break;
        }
    }
    const bool ascii = formato == "ascii";
    if (!ascii && formato != "binary_little_endian")
        throw runtime_error("Formato PLY no soportado: " + formato);

    // --- Datos ---
    for (const Elemento& e : elementos) {
        const bool esVertice = e.nombre == "vertex", esCara = e.nombre == "face";
        bool tieneColor = false;
        for (const Propiedad& p : e.propiedades) tieneColor |= p.nombre == "red";
        if (esVertice) {
            m.vertices.reserve(3 * e.cantidad);
            if (tieneColor) m.colores.reserve(3 * e.cantidad);
        }
        for (size_t i = 0; i < e.cantidad; ++i) {
            for (const Propiedad& p : e.propiedades) {
                if (p.esLista) {
                    vector<double> valores;
                    double cantidad;
                    if (ascii) {
                        archivo >> cantidad;
                        valores.resize(static_cast<size_t>(cantidad));
                        for (double& v : valores) archivo >> v;
                    } else {
                        unsigned char tmp[8];
                        archivo.read(reinterpret_cast<char*>(tmp), tamanoTipo(p.tipoCantidad));
                        cantidad = leerValor(tmp, p.tipoCantidad);
                        valores.resize(static_cast<size_t>(cantidad));
                        for (double& v : valores) {
                            archivo.read(reinterpret_cast<char*>(tmp), tamanoTipo(p.tipo));
                            v = leerValor(tmp, p.tipo);
                        }
                    }
                    // Polígonos de más de 3 lados se dividen en abanico.
                    if (esCara && (p.nombre == "vertex_indices" || p.nombre == "vertex_index"))
                        for (size_t k = 2; k < valores.size(); ++k)
                            m.indices.insert(m.indices.end(), {unsigned(valores[0]), unsigned(valores[k - 1]),
                                                               unsigned(valores[k])});
                    continue;
                }
                double valor;
                if (ascii) {
                    archivo >> valor;
                } else {
                    unsigned char tmp[8];
                    archivo.read(reinterpret_cast<char*>(tmp), tamanoTipo(p.tipo));
                    valor = leerValor(tmp, p.tipo);
                }
                if (!esVertice) continue;
                if (p.nombre == "x" || p.nombre == "y" || p.nombre == "z") m.vertices.push_back(float(valor));
                else if (p.nombre == "red" || p.nombre == "green" || p.nombre == "blue")
                    m.colores.push_back(static_cast<unsigned char>(valor));
            }
            if (!archivo) throw runtime_error("El archivo PLY está incompleto: " + ruta);
        }
    }
}

// ============================================================
// Lectura de OBJ (vértices, color por vértice opcional y caras)
// ============================================================

void cargarOBJ(const string& ruta, Modelo& m) {
    ifstream archivo(ruta);
    if (!archivo) throw runtime_error("No se pudo abrir " + ruta);
    string linea;
    while (getline(archivo, linea)) {
        istringstream ss(linea);
        string clave;
        ss >> clave;
        if (clave == "v") {
            float x, y, z, r, g, b;
            ss >> x >> y >> z;
            m.vertices.insert(m.vertices.end(), {x, y, z});
            if (ss >> r >> g >> b)  // extensión "v x y z r g b" con colores entre 0 y 1
                for (float c : {r, g, b})
                    m.colores.push_back((unsigned char)(clamp(c, 0.0f, 1.0f) * 255.0f + 0.5f));
        } else if (clave == "f") {
            vector<unsigned> cara;
            string v;
            while (ss >> v) cara.push_back(unsigned(atoi(v.c_str()) - 1));  // "a/b/c" -> a
            for (size_t k = 2; k < cara.size(); ++k)
                m.indices.insert(m.indices.end(), {cara[0], cara[k - 1], cara[k]});
        }
    }
}

// ============================================================
// Lectura de XYZ (solo puntos, sin conectividad)
// ============================================================

void cargarXYZ(const string& ruta, Modelo& m) {
    ifstream archivo(ruta);
    if (!archivo) throw runtime_error("No se pudo abrir " + ruta);
    string linea;
    while (getline(archivo, linea)) {
        istringstream ss(linea);
        float x, y, z;
        if (ss >> x >> y >> z) m.vertices.insert(m.vertices.end(), {x, y, z});  // otras líneas se ignoran
    }
}

// ============================================================
// Preparación: normales, centro y escala
// ============================================================

// Normal por vértice = suma de las normales de sus triángulos (ponderadas por área).
void calcularNormales(Modelo& m) {
    m.normales.assign(m.vertices.size(), 0.0f);
    for (size_t t = 0; t < m.indices.size(); t += 3) {
        const float* a = &m.vertices[3 * m.indices[t]];
        const float* b = &m.vertices[3 * m.indices[t + 1]];
        const float* c = &m.vertices[3 * m.indices[t + 2]];
        const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const float v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const float n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        for (int k = 0; k < 3; ++k)
            for (int e = 0; e < 3; ++e) m.normales[3 * m.indices[t + k] + e] += n[e];
    }
    for (size_t i = 0; i < m.normales.size(); i += 3) {
        float* n = &m.normales[i];
        const float largo = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (largo > 1e-12f) { n[0] /= largo; n[1] /= largo; n[2] /= largo; }
    }
}

// Centro y radio robustos: los fragmentos sueltos lejanos no desplazan la vista.
// Si el archivo trae la orientación del pipeline, su origen ya es el centro de la
// caja del objeto; si no, se usa la mediana. El radio es un percentil de la
// distancia al centro. Todo se calcula en las coordenadas ya orientadas.
void centroYRadio(const Modelo& m, bool orientado, float centro[3], float& radio) {
    const auto& T = m.orientacion;
    const size_t n = m.numVertices();
    vector<float> eje[3];
    for (auto& e : eje) e.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const float* p = &m.vertices[3 * i];
        for (int f = 0; f < 3; ++f)
            eje[f].push_back(float(T[4 * f] * p[0] + T[4 * f + 1] * p[1] + T[4 * f + 2] * p[2] + T[4 * f + 3]));
    }
    for (int f = 0; f < 3; ++f) {
        if (orientado) {
            centro[f] = 0;
            continue;
        }
        vector<float> copia = eje[f];
        nth_element(copia.begin(), copia.begin() + n / 2, copia.end());
        centro[f] = copia[n / 2];
    }
    vector<float> distancias(n);
    for (size_t i = 0; i < n; ++i) {
        const float dx = eje[0][i] - centro[0], dy = eje[1][i] - centro[1], dz = eje[2][i] - centro[2];
        distancias[i] = sqrt(dx * dx + dy * dy + dz * dz);
    }
    const size_t k = size_t((orientado ? 0.75 : 0.95) * double(n - 1));
    nth_element(distancias.begin(), distancias.begin() + k, distancias.end());
    radio = max(distancias[k], 1e-6f);
}

// ============================================================
// Estado de la vista
// ============================================================

Modelo modelo;
float centro[3] = {0, 0, 0}, radio = 1;
float rotX = 15, rotY = -25, zoom = 1;
float tamPunto = 2;
int modo = 2;  // 0 = puntos, 1 = alambre, 2 = sólido
bool usarColor = true, arrastrando = false;
int mouseX = 0, mouseY = 0;
string rutaCaptura;

void reiniciarVista() {
    rotX = 15;
    rotY = -25;
    zoom = 1;
}

// ============================================================
// Dibujo
// ============================================================

void dibujarModelo() {
    const bool hayColor = usarColor && !modelo.colores.empty();
    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(3, GL_FLOAT, 0, modelo.vertices.data());
    if (hayColor) {
        glEnableClientState(GL_COLOR_ARRAY);
        glColorPointer(3, GL_UNSIGNED_BYTE, 0, modelo.colores.data());
    } else {
        glColor3f(modo == 1 ? 0.1f : 0.78f, modo == 1 ? 0.25f : 0.78f, modo == 1 ? 0.8f : 0.8f);
    }

    if (modo == 0 || modelo.indices.empty()) {
        glDisable(GL_LIGHTING);
        if (!hayColor) glColor3f(0.85f, 0.85f, 0.85f);
        glPointSize(tamPunto);
        glDrawArrays(GL_POINTS, 0, GLsizei(modelo.numVertices()));
    } else {
        const bool solido = modo == 2;
        if (solido) {
            glEnable(GL_LIGHTING);
            glEnableClientState(GL_NORMAL_ARRAY);
            glNormalPointer(GL_FLOAT, 0, modelo.normales.data());
        } else {
            glDisable(GL_LIGHTING);
        }
        glPolygonMode(GL_FRONT_AND_BACK, solido ? GL_FILL : GL_LINE);
        glDrawElements(GL_TRIANGLES, GLsizei(modelo.indices.size()), GL_UNSIGNED_INT, modelo.indices.data());
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glDisableClientState(GL_NORMAL_ARRAY);
    }
    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
}

// Guarda el contenido de la ventana como PPM (formato de imagen sin librerías).
void guardarCaptura(const string& ruta) {
    const int w = glutGet(GLUT_WINDOW_WIDTH), h = glutGet(GLUT_WINDOW_HEIGHT);
    vector<unsigned char> pixeles(size_t(3) * w * h);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixeles.data());
    ofstream salida(ruta, ios::binary);
    salida << "P6\n" << w << " " << h << "\n255\n";
    for (int y = h - 1; y >= 0; --y)  // OpenGL empieza por la fila de abajo
        salida.write(reinterpret_cast<const char*>(&pixeles[size_t(3) * w * y]), 3 * w);
    cout << "Captura guardada en " << ruta << endl;
}

void display() {
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // Luz fija respecto a la cámara (como una linterna sobre el hombro).
    const GLfloat posicionLuz[] = {0.4f, 0.6f, 1.0f, 0.0f};
    glLightfv(GL_LIGHT0, GL_POSITION, posicionLuz);

    // Cámara: el objeto (radio 1 tras escalar) se ve a 3 unidades.
    glTranslatef(0, 0, -3.0f);
    glRotatef(rotX, 1, 0, 0);
    glRotatef(rotY, 0, 1, 0);
    const float s = zoom / radio;
    glScalef(s, s, s);
    glTranslatef(-centro[0], -centro[1], -centro[2]);
    glMultTransposeMatrixd(modelo.orientacion.data());  // matriz por filas -> transpuesta para OpenGL

    dibujarModelo();

    // La captura se lee del búfer trasero antes de intercambiarlo: después del
    // intercambio su contenido queda indefinido.
    if (!rutaCaptura.empty()) {
        glFinish();
        glReadBuffer(GL_BACK);
        guardarCaptura(rutaCaptura);
        exit(0);
    }
    glutSwapBuffers();
}

void reshape(int w, int h) {
    glViewport(0, 0, w, max(h, 1));
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(40.0, double(w) / max(h, 1), 0.05, 50.0);
    glMatrixMode(GL_MODELVIEW);
}

// ============================================================
// Interacción
// ============================================================

void teclado(unsigned char tecla, int, int) {
    switch (tecla) {
        case 'p': case 'P': modo = 0; break;
        case 'w': case 'W': modo = 1; break;
        case 'f': case 'F': modo = 2; break;
        case 'c': case 'C': usarColor = !usarColor; break;
        case '+': zoom *= 1.1f; break;
        case '-': zoom /= 1.1f; break;
        case '[': tamPunto = max(1.0f, tamPunto - 1); break;
        case ']': tamPunto = min(10.0f, tamPunto + 1); break;
        case 'r': case 'R': reiniciarVista(); break;
        case 27: exit(0);
    }
    glutPostRedisplay();
}

void teclasEspeciales(int tecla, int, int) {
    if (tecla == GLUT_KEY_LEFT) rotY -= 5;
    if (tecla == GLUT_KEY_RIGHT) rotY += 5;
    if (tecla == GLUT_KEY_UP) rotX -= 5;
    if (tecla == GLUT_KEY_DOWN) rotX += 5;
    glutPostRedisplay();
}

void mouse(int boton, int estado, int x, int y) {
    if (boton == GLUT_LEFT_BUTTON) {
        arrastrando = estado == GLUT_DOWN;
        mouseX = x;
        mouseY = y;
    }
    // En freeglut la rueda llega como botones 3 (arriba) y 4 (abajo).
    if (estado == GLUT_DOWN && (boton == 3 || boton == 4)) {
        zoom *= boton == 3 ? 1.1f : 1 / 1.1f;
        glutPostRedisplay();
    }
}

void movimientoMouse(int x, int y) {
    if (!arrastrando) return;
    rotY += (x - mouseX) * 0.5f;
    rotX += (y - mouseY) * 0.5f;
    mouseX = x;
    mouseY = y;
    glutPostRedisplay();
}

void configurarIluminacion() {
    const GLfloat ambiente[] = {0.3f, 0.3f, 0.3f, 1}, difusa[] = {0.8f, 0.8f, 0.8f, 1};
    glLightfv(GL_LIGHT0, GL_AMBIENT, ambiente);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, difusa);
    glEnable(GL_LIGHT0);
    // La malla puede quedar abierta: se iluminan ambas caras.
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE);
    // El color de cada vértice actúa como color del material.
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
    glEnable(GL_COLOR_MATERIAL);
    glShadeModel(GL_SMOOTH);
}

// ============================================================
// Programa principal
// ============================================================

int main(int argc, char** argv) {
    glutInit(&argc, argv);
    if (argc < 2) {
        cerr << "Uso: " << argv[0] << " <modelo.ply|modelo.obj|modelo.xyz> [--captura imagen.ppm]" << endl;
        return 1;
    }
    const string ruta = argv[1];
    char modoInicial = 0;
    for (int i = 2; i + 1 < argc; ++i) {
        const string opcion = argv[i];
        if (opcion == "--captura") rutaCaptura = argv[i + 1];
        else if (opcion == "--modo") modoInicial = argv[i + 1][0];
        else if (opcion == "--zoom") zoom = float(atof(argv[i + 1]));
    }

    try {
        const string ext = ruta.substr(ruta.find_last_of('.') + 1);
        if (ext == "obj" || ext == "OBJ") cargarOBJ(ruta, modelo);
        else if (ext == "xyz" || ext == "XYZ") cargarXYZ(ruta, modelo);
        else cargarPLY(ruta, modelo);
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
    if (modelo.numVertices() == 0) {
        cerr << "El modelo no tiene vértices." << endl;
        return 1;
    }
    if (modelo.colores.size() != modelo.vertices.size()) modelo.colores.clear();
    for (unsigned i : modelo.indices)
        if (i >= modelo.numVertices()) {
            cerr << "Índice de vértice fuera de rango." << endl;
            return 1;
        }
    calcularNormales(modelo);
    centroYRadio(modelo, modelo.orientado, centro, radio);
    if (modoInicial == 'p') modo = 0;
    if (modoInicial == 'w') modo = 1;
    if (modoInicial == 'f') modo = 2;
    if (modelo.indices.empty()) modo = 0;

    cout << ruta << endl
         << "Vértices: " << modelo.numVertices() << "  Triángulos: " << modelo.numTriangulos()
         << "  Color: " << (modelo.colores.empty() ? "no" : "sí") << endl
         << "Ratón/flechas: rotar · rueda o +/-: zoom · P/W/F: puntos/alambre/sólido" << endl
         << "C: color/gris · [ ]: tamaño de punto · R: reiniciar · Esc: salir" << endl;

    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(1000, 750);
    glutCreateWindow(("Visor 3D - " + ruta.substr(ruta.find_last_of('/') + 1)).c_str());
    glClearColor(0.08f, 0.14f, 0.16f, 1);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_NORMALIZE);
    configurarIluminacion();

    glutDisplayFunc(display);
    glutReshapeFunc(reshape);
    glutKeyboardFunc(teclado);
    glutSpecialFunc(teclasEspeciales);
    glutMouseFunc(mouse);
    glutMotionFunc(movimientoMouse);
    glutMainLoop();
    return 0;
}
